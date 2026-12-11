"""Fit strategy-model parameters from cleaned FastF1 lap data.

Input is the output of `fastf1_loader.clean_laps`. Pace and wear come from
one least-squares regression over every compound in the session:

    lap_time = pace[c] + fuel_slope * lap_number + wear_rate[c] * tyre_age + noise

The fuel slope is shared by all compounds. Fitting each compound on its own
would push the fuel effect into its wear rate: a compound used mostly late in
the race would look like it wears less than it does, because the car was
getting lighter over the same laps.

The other parameters are simpler estimates:

- the spread in wear rate between stints, from each stint's own fitted slope
- tyre life, from the stint lengths drivers actually ran
- cliff factor, from laps run past that tyre life, and the spread of the cliff lap
  when there are enough such laps
- pit stop loss, from the in-lap and out-lap slowdown against each driver's
  normal pace
- lap-to-lap noise, from the regression residuals
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy.models import TyreCompound, Weather
from strategy.uncertainty import CompoundUncertainty, RaceUncertainty

MIN_LAPS_PER_COMPOUND = 20   # fewer clean laps than this and the compound is dropped
MIN_CONFIDENT_LAPS = 30      # fewer than this and the fit is kept but flagged low confidence
MIN_TYRE_LIFE_RANGE = 6      # laps of tyre age spread needed to trust the intercept at age 0
MIN_STINTS = 2               # laps from a single stint cannot be told apart from that driver's pace
MIN_LAPS_PAST_CLIFF = 10     # laps beyond tyre_life needed to fit a cliff factor
MIN_STINT_LAPS = 6           # clean laps a stint needs before its own wear slope is used
MIN_STINT_AGE_RANGE = 4      # laps of tyre age a stint needs before its own wear slope is used
MIN_STINTS_FOR_SPREAD = 3    # stints needed to estimate a spread between stints
OUTLIER_STD_THRESHOLD = 3.0  # residuals beyond this many std devs are dropped before the refit
DEFAULT_CLIFF_FACTOR = 0.15  # used when there is too little data past the cliff
ASSUMED_CLIFF_ONSET_STD_FRACTION = 0.10  # cliff lap spread as a fraction of tyre life when the cliff is not fitted
FALLBACK_PIT_LOSS_MEAN = 22.0  # used when the session has no usable pit stops
FALLBACK_PIT_LOSS_STD = 2.0
MAX_PLAUSIBLE_PIT_LOSS = 120.0  # s, longer than this is a penalty, red flag or data glitch


@dataclass
class CompoundFit:
    compound: TyreCompound
    n_laps: int
    cliff_factor_fitted: bool  # False when DEFAULT_CLIFF_FACTOR was used
    low_confidence: bool       # thin sample: read pace_delta and wear_rate as rough
    wear_rate_std: float       # std dev of wear rate between stints, which feeds the Monte Carlo model
    cliff_onset_std: float     # spread of the cliff lap: observed if the cliff was fitted, else assumed (10% of life)
    wear_rate_se: float        # standard error of the mean wear rate, how well the mean is known
    wear_spread_stints: int    # stints behind wear_rate_std, or 0 if it fell back to wear_rate_se


@dataclass
class SessionCalibration:
    base_lap_time: float          # s, fastest compound at tyre age 0, at the fuel load of the middle lap
    fuel_effect_s_per_lap: float  # negative: laps get quicker as fuel burns off
    lap_time_noise_std: float
    weather: Weather
    pit_stop_loss_mean: float
    pit_stop_loss_std: float
    n_pit_stops: int
    total_laps: int
    compounds: dict[str, CompoundFit]  # keyed by FastF1 compound name, e.g. "SOFT"

    def to_uncertainty(self) -> RaceUncertainty:
        """Build the `RaceUncertainty` that strategy.monte_carlo takes."""
        return RaceUncertainty(
            lap_time_noise_std=self.lap_time_noise_std,
            pit_stop_std=self.pit_stop_loss_std,
            # Keyed by TyreCompound.name ("Soft"), which is what the Monte
            # Carlo code looks up, not the FastF1 name ("SOFT") used in self.compounds.
            compounds={
                fit.compound.name: CompoundUncertainty(
                    wear_rate_std=fit.wear_rate_std, cliff_onset_std=fit.cliff_onset_std)
                for fit in self.compounds.values()
            },
        )


def _design_matrix(data: pd.DataFrame, compound_names: list[str]):
    """Columns: k pace intercepts, k wear slopes, then the shared fuel slope."""
    k = len(compound_names)
    X = np.zeros((len(data), 2 * k + 1))
    y = data["LapTimeSeconds"].to_numpy()
    compound_col = data["Compound"].to_numpy()
    tyre_life = data["TyreLife"].to_numpy()

    for i, name in enumerate(compound_names):
        is_compound = compound_col == name
        X[is_compound, i] = 1.0
        X[is_compound, k + i] = tyre_life[is_compound]
    X[:, 2 * k] = data["LapNumber"].to_numpy()
    return X, y


def _fit_pace_and_wear(clean: pd.DataFrame, compound_names: list[str]):
    """Ordinary least squares fit of the model in the module docstring.

    The pace intercepts are lap times at tyre age 0 and lap number 0, so only
    the differences between compounds mean anything on their own.

    One bad lap (traffic, a lock-up) pulls a linear fit hard when a compound
    has few laps. The fit is run once, laps with residuals beyond
    OUTLIER_STD_THRESHOLD standard deviations are dropped, and it is run again.

    Returns (pace, wear, wear_se, fuel_slope, residual_std). The first three
    are dicts keyed by compound name. `wear_se` is the standard error of each
    mean wear rate. It says how well the mean is known, not how much one tyre
    differs from another, so `_stint_wear_spread` supplies the Monte Carlo
    spread when there are enough stints.
    """
    X, y = _design_matrix(clean, compound_names)
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coeffs
    residual_std = np.std(residuals)

    if residual_std > 0:
        keep = np.abs(residuals) <= OUTLIER_STD_THRESHOLD * residual_std
        # Refit only if some laps were dropped, and never more than 20% of
        # them, so a spread-out dataset is not cut down to its middle.
        if len(clean) * 0.8 <= keep.sum() < len(clean):
            X, y = _design_matrix(clean[keep], compound_names)
            coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
            residuals = y - X @ coeffs
            residual_std = np.std(residuals)

    n, p = X.shape
    sigma2 = float(np.sum(residuals ** 2) / max(n - p, 1))
    # pinv, not inv: a compound run over a narrow range of tyre ages can make X^T X near-singular.
    coeff_se = np.sqrt(np.clip(np.diag(sigma2 * np.linalg.pinv(X.T @ X)), 0.0, None))

    k = len(compound_names)
    pace = {name: float(coeffs[i]) for i, name in enumerate(compound_names)}
    wear = {name: float(coeffs[k + i]) for i, name in enumerate(compound_names)}
    wear_se = {name: float(coeff_se[k + i]) for i, name in enumerate(compound_names)}
    return pace, wear, wear_se, float(coeffs[2 * k]), float(residual_std)


def _tyre_life_stats(laps: pd.DataFrame, compound: str) -> tuple[int, float]:
    """Return (tyre_life, stint_length_std) for a compound.

    Both come from the longest tyre age each driver reached in each stint on
    that compound. tyre_life is the 90th percentile and the other value is the
    standard deviation. Uses all laps, not just clean ones, because a stint's
    length counts even when its in-lap and out-lap are excluded elsewhere.

    The spread comes from strategy choices as much as from the tyre, so it is
    only a rough stand-in for the spread of the cliff lap. The caller uses it
    only when the cliff itself was fitted from data.
    """
    stint_max_age = laps[laps["Compound"] == compound].groupby(["Driver", "Stint"])["TyreLife"].max()
    if stint_max_age.empty:
        return 20, 2.0  # compounds are only fitted with enough laps, so this should not happen
    onset_std = float(stint_max_age.std()) if len(stint_max_age) > 1 else 0.0
    return int(np.percentile(stint_max_age, 90)), onset_std if onset_std > 0 else 2.0


def _stint_wear_spread(clean: pd.DataFrame, compound: str, fuel_slope: float) -> tuple[float, int] | None:
    """Spread in wear rate between stints on one compound.

    Each stint with enough laps gets its own slope of fuel-corrected lap time
    against tyre age, with its own intercept so that driver and car pace drop
    out. The spread of those slopes is the spread between tyres. It is not the
    standard error of the mean wear rate, which only says how well the average
    is known and shrinks as more laps are added.

    A stint's slope is itself noisy, so the mean variance of the slope
    estimates is subtracted from the variance between slopes. If that leaves
    nothing, the spread is 0.

    Returns (std, number of stints), or None if fewer than
    MIN_STINTS_FOR_SPREAD stints qualify.
    """
    subset = clean[clean["Compound"] == compound]
    slopes, slope_variances = [], []
    for _, stint in subset.groupby(["Driver", "Stint"]):
        age = stint["TyreLife"].to_numpy()
        if len(stint) < MIN_STINT_LAPS or age.max() - age.min() < MIN_STINT_AGE_RANGE:
            continue
        y = stint["LapTimeSeconds"].to_numpy() - fuel_slope * stint["LapNumber"].to_numpy()
        age_centred = age - age.mean()
        sxx = float(np.sum(age_centred ** 2))
        slope = float(np.sum(age_centred * (y - y.mean())) / sxx)
        residual = y - y.mean() - slope * age_centred
        sigma2 = float(np.sum(residual ** 2) / (len(stint) - 2))
        slopes.append(slope)
        slope_variances.append(sigma2 / sxx)

    if len(slopes) < MIN_STINTS_FOR_SPREAD:
        return None
    true_variance = float(np.var(slopes, ddof=1)) - float(np.mean(slope_variances))
    return float(np.sqrt(max(true_variance, 0.0))), len(slopes)


def _fit_cliff_factor(clean: pd.DataFrame, compound: str, tyre_life: int,
                      pace: float, wear_rate: float, fuel_slope: float) -> tuple[float, bool]:
    """Fit the quadratic penalty from laps run past `tyre_life`.

    Returns (cliff_factor, fitted). `fitted` is False when there were too few
    laps past the cliff, or the fit came out non-positive, and the default was used.
    """
    subset = clean[(clean["Compound"] == compound) & (clean["TyreLife"] > tyre_life)]
    if len(subset) < MIN_LAPS_PAST_CLIFF:
        return DEFAULT_CLIFF_FACTOR, False

    overage = (subset["TyreLife"] - tyre_life).to_numpy()
    linear_part = pace + wear_rate * subset["TyreLife"].to_numpy() + fuel_slope * subset["LapNumber"].to_numpy()
    residual = subset["LapTimeSeconds"].to_numpy() - linear_part

    # residual = cliff_factor * overage^2, least squares through the origin
    denom = float(np.sum(overage ** 4))
    cliff_factor = float(np.sum(residual * overage ** 2) / denom) if denom > 0 else 0.0
    if cliff_factor <= 0:
        return DEFAULT_CLIFF_FACTOR, False
    return cliff_factor, True


def _fit_pit_stop_loss(laps: pd.DataFrame) -> tuple[float, float, int]:
    """Return (mean, std, count) of the time lost per pit stop.

    One stop costs (in-lap time - reference pace) + (out-lap time - reference
    pace), where the reference is that driver's median clean lap. This covers
    the whole stop: slowing into the pits, the pit lane limit, the stationary
    time and the slow out-lap, without needing pit lane timing.
    """
    losses = []
    for _, driver_laps in laps.groupby("Driver"):
        driver_laps = driver_laps.sort_values("LapNumber")
        clean = driver_laps[
            driver_laps["PitInTime"].isna() & driver_laps["PitOutTime"].isna() & driver_laps["IsAccurate"]
        ]
        if len(clean) < 5:
            continue
        reference_pace = clean["LapTime"].dt.total_seconds().median()

        in_laps = driver_laps[driver_laps["PitInTime"].notna()]
        out_laps = driver_laps[driver_laps["PitOutTime"].notna()]

        for _, in_lap in in_laps.iterrows():
            out_lap = out_laps[out_laps["LapNumber"] == in_lap["LapNumber"] + 1]
            if out_lap.empty or pd.isna(in_lap["LapTime"]) or pd.isna(out_lap.iloc[0]["LapTime"]):
                continue
            in_time = in_lap["LapTime"].total_seconds()
            out_time = out_lap.iloc[0]["LapTime"].total_seconds()
            loss = (in_time - reference_pace) + (out_time - reference_pace)
            if 0 < loss < MAX_PLAUSIBLE_PIT_LOSS:
                losses.append(loss)

    if not losses:
        return FALLBACK_PIT_LOSS_MEAN, FALLBACK_PIT_LOSS_STD, 0
    return float(np.mean(losses)), float(np.std(losses)), len(losses)


def _is_low_confidence(clean: pd.DataFrame, laps: pd.DataFrame, compound: str, n_laps: int) -> bool:
    """True if the compound's sample is too thin to read its numbers closely.

    Three cases: too few laps, a narrow range of tyre ages (the pace intercept
    is an extrapolation back to age 0), or laps from a single stint (which
    cannot be told apart from that driver's own pace).
    """
    if n_laps < MIN_CONFIDENT_LAPS:
        return True

    ages = clean.loc[clean["Compound"] == compound, "TyreLife"]
    if ages.max() - ages.min() < MIN_TYRE_LIFE_RANGE:
        return True

    n_stints = laps[laps["Compound"] == compound].groupby(["Driver", "Stint"]).ngroups
    return n_stints < MIN_STINTS


def _infer_weather(laps: pd.DataFrame) -> Weather:
    """Wet if any wet tyres were used, damp if any intermediates, otherwise dry."""
    compounds_used = set(laps["Compound"].dropna().unique())
    if "WET" in compounds_used:
        return Weather.WET
    if "INTERMEDIATE" in compounds_used:
        return Weather.DAMP
    return Weather.DRY


def calibrate_from_session(laps: pd.DataFrame, clean: pd.DataFrame) -> SessionCalibration:
    """Fit a `SessionCalibration` from a session's raw and cleaned laps.

    `laps` supplies stint lengths and pit stops, which need the in-laps and
    out-laps that `clean` leaves out. `clean` supplies the regression.

    Raises ValueError if no compound has MIN_LAPS_PER_COMPOUND clean laps.
    """
    compound_counts = clean["Compound"].value_counts()
    compound_names = [c for c, count in compound_counts.items() if count >= MIN_LAPS_PER_COMPOUND]
    if not compound_names:
        raise ValueError(f"No compound has {MIN_LAPS_PER_COMPOUND} or more clean laps to fit.")

    pace, wear, wear_se, fuel_slope, noise_std = _fit_pace_and_wear(clean, compound_names)

    # The fitted pace is the intercept at lap number 0, which sits above real
    # lap times by about a race's worth of fuel burn-off. The strategy model
    # has no fuel term, so the base lap time is moved to the middle lap's fuel
    # load. A modelled race total is then close to a real one.
    total_laps = int(laps["LapNumber"].max())
    fastest_pace = min(pace.values())
    base_lap_time = fastest_pace + fuel_slope * (total_laps + 1) / 2

    compounds: dict[str, CompoundFit] = {}
    for name in compound_names:
        tyre_life, stint_length_std = _tyre_life_stats(laps, name)
        cliff_factor, cliff_fitted = _fit_cliff_factor(clean, name, tyre_life, pace[name], wear[name], fuel_slope)
        onset_std = stint_length_std if cliff_fitted else ASSUMED_CLIFF_ONSET_STD_FRACTION * tyre_life
        n_laps = int(compound_counts[name])
        spread = _stint_wear_spread(clean, name, fuel_slope)

        compounds[name] = CompoundFit(
            compound=TyreCompound(
                name=name.title(),
                pace_delta=pace[name] - fastest_pace,
                wear_rate=max(wear[name], 0.0),  # the model has no negative wear
                tyre_life=tyre_life,
                cliff_factor=cliff_factor,
                wet_suitable=name in ("INTERMEDIATE", "WET"),
            ),
            n_laps=n_laps,
            cliff_factor_fitted=cliff_fitted,
            low_confidence=_is_low_confidence(clean, laps, name, n_laps),
            wear_rate_std=spread[0] if spread is not None else wear_se[name],
            cliff_onset_std=onset_std,
            wear_rate_se=wear_se[name],
            wear_spread_stints=spread[1] if spread is not None else 0,
        )

    pit_mean, pit_std, n_stops = _fit_pit_stop_loss(laps)

    return SessionCalibration(
        base_lap_time=base_lap_time,
        fuel_effect_s_per_lap=fuel_slope,
        lap_time_noise_std=noise_std,
        weather=_infer_weather(laps),
        pit_stop_loss_mean=pit_mean,
        pit_stop_loss_std=pit_std,
        n_pit_stops=n_stops,
        total_laps=total_laps,
        compounds=compounds,
    )
