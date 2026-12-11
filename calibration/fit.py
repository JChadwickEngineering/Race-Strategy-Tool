"""Fits strategy.models / strategy.uncertainty objects from cleaned FastF1
lap data (calibration.fastf1_loader.clean_laps output).

Lap time is modelled as one combined least-squares regression across every
compound present in the session:

    lap_time = compound_pace[c] + fuel_slope * lap_number
               + wear_rate[c] * tyre_age + noise

Fitting every compound's pace and wear rate together with a single shared
fuel-burn slope (laps get quicker through the race as fuel burns off)
matters: fitting wear_rate per compound in isolation would let the fuel
trend leak into it — a compound that happens to run mostly in the second
half of the race would look like it degrades less than it really does,
just because the fuel effect was working in its favour over that window.

Everything downstream is a straightforward per-compound estimate: tyre
life from the stint lengths drivers actually ran, the cliff penalty from
laps run past that point, pit stop loss from the in-lap/out-lap time
penalty relative to each driver's normal pace, and residual noise from
what the regression didn't explain.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy.models import TyreCompound, Weather
from strategy.uncertainty import RaceUncertainty, CompoundUncertainty

MIN_LAPS_PER_COMPOUND = 20      # below this, a compound is dropped entirely rather than fitted
MIN_CONFIDENT_LAPS = 30         # below this, the compound is fitted but flagged low-confidence
MIN_TYRE_LIFE_RANGE = 6         # laps of age spread needed to trust an extrapolated pace intercept
MIN_STINTS = 2                  # a single stint from one driver can't be distinguished from that driver's pace
MIN_LAPS_PAST_CLIFF = 10
OUTLIER_STD_THRESHOLD = 3.0     # residuals beyond this many std devs are dropped and the fit is redone once
DEFAULT_CLIFF_FACTOR = 0.15
FALLBACK_PIT_LOSS_MEAN = 22.0
FALLBACK_PIT_LOSS_STD = 2.0


@dataclass
class CompoundFit:
    compound: TyreCompound
    n_laps: int
    cliff_factor_fitted: bool  # False if MIN_LAPS_PAST_CLIFF wasn't met and DEFAULT_CLIFF_FACTOR was used
    low_confidence: bool       # True if n_laps, tyre-age spread or stint count is thin — treat pace_delta/wear_rate as indicative, not precise
    wear_rate_std: float       # OLS standard error of the fitted wear_rate — feeds CompoundUncertainty directly
    cliff_onset_std: float     # std dev of observed stint lengths for this compound — feeds CompoundUncertainty


@dataclass
class SessionCalibration:
    base_lap_time: float
    fuel_effect_s_per_lap: float   # negative: laps get quicker as fuel burns off
    lap_time_noise_std: float
    weather: Weather
    pit_stop_loss_mean: float
    pit_stop_loss_std: float
    n_pit_stops: int
    total_laps: int
    compounds: dict[str, CompoundFit]  # keyed by FastF1 compound name, e.g. "SOFT"

    def to_uncertainty(self) -> RaceUncertainty:
        """Bridges this calibration into strategy.monte_carlo's input type,
        so the Monte Carlo layer's uncertainty comes from what the data
        actually showed rather than hand-picked defaults."""
        return RaceUncertainty(
            lap_time_noise_std=self.lap_time_noise_std,
            pit_stop_std=self.pit_stop_loss_std,
            compounds={
                # keyed by TyreCompound.name (title-cased, e.g. "Soft"), matching
                # how strategy.monte_carlo looks compounds up — not the raw
                # FastF1 name (e.g. "SOFT") used to key self.compounds itself.
                fit.compound.name: CompoundUncertainty(wear_rate_std=fit.wear_rate_std, cliff_onset_std=fit.cliff_onset_std)
                for fit in self.compounds.values()
            },
        )


def _design_matrix(data: pd.DataFrame, compound_names: list[str]):
    n = len(data)
    k = len(compound_names)
    X = np.zeros((n, 2 * k + 1))
    y = data["LapTimeSeconds"].to_numpy()
    lap_number = data["LapNumber"].to_numpy()
    compound_col = data["Compound"].to_numpy()
    tyre_life = data["TyreLife"].to_numpy()

    for i, name in enumerate(compound_names):
        mask = compound_col == name
        X[mask, i] = 1.0                    # per-compound pace intercept
        X[mask, k + i] = tyre_life[mask]     # per-compound wear slope
    X[:, 2 * k] = lap_number                 # shared fuel-burn slope
    return X, y


def _fit_pace_and_wear(clean: pd.DataFrame, compound_names: list[str]):
    """Combined OLS fit: one pace intercept and one wear slope per
    compound, plus a single shared fuel-burn slope.

    A single anomalous lap (a backmarker stuck in traffic, a brief lock-up)
    has outsized leverage on a linear fit when a compound's sample is
    small. This fits once, drops laps whose residual exceeds
    OUTLIER_STD_THRESHOLD standard deviations, and refits on the trimmed
    set — standard practice for lap time data, and the reason
    Bahrain 2023's 8-lap Medium sample (see tests/test_calibration.py)
    needs the stricter confidence gates in calibrate_from_session rather
    than being trusted outright even after trimming.

    Returns (pace: dict[name, float], wear: dict[name, float],
    wear_se: dict[name, float], fuel_slope: float, residual_std: float).
    `wear_se` is the OLS standard error of each compound's wear_rate
    coefficient — how much that estimate would plausibly move around given
    the noise actually observed, not a guess. It becomes
    CompoundUncertainty.wear_rate_std for the Monte Carlo layer.
    """
    X, y = _design_matrix(clean, compound_names)
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coeffs
    residual_std = np.std(residuals)

    if residual_std > 0:
        keep = np.abs(residuals) <= OUTLIER_STD_THRESHOLD * residual_std
        # Only refit if trimming actually dropped a modest number of
        # points — never more than 20%, so a genuinely multi-modal
        # dataset doesn't get silently gutted.
        if keep.sum() < len(clean) and keep.sum() >= 0.8 * len(clean):
            X, y = _design_matrix(clean[keep], compound_names)
            coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
            residuals = y - X @ coeffs
            residual_std = np.std(residuals)

    n, p = X.shape
    degrees_of_freedom = max(n - p, 1)
    sigma2 = float(np.sum(residuals ** 2) / degrees_of_freedom)
    # pinv rather than inv: compounds with near-collinear columns (e.g. a
    # compound run over a very narrow age range) can make X^T X near-singular.
    coeff_cov = sigma2 * np.linalg.pinv(X.T @ X)
    coeff_se = np.sqrt(np.clip(np.diag(coeff_cov), 0.0, None))

    k = len(compound_names)
    pace = {name: float(coeffs[i]) for i, name in enumerate(compound_names)}
    wear = {name: float(coeffs[k + i]) for i, name in enumerate(compound_names)}
    wear_se = {name: float(coeff_se[k + i]) for i, name in enumerate(compound_names)}
    fuel_slope = float(coeffs[2 * k])
    return pace, wear, wear_se, fuel_slope, float(residual_std)


def _tyre_life_stats(laps: pd.DataFrame, compound: str) -> tuple[int, float]:
    """Data-grounded proxy for tyre_life and its variability.

    tyre_life: the 90th percentile of the longest tyre age drivers
    actually ran that compound to, across all stints in the session (uses
    every stint, not just the clean-lap subset — how long a stint ran is
    informative even including its in/out laps).

    cliff_onset_std: the std dev of those same per-stint max ages — how
    much stint length actually varied is a reasonable proxy for how much
    the cliff point itself varies (not every tyre of the same compound
    falls off on exactly the same lap).
    """
    stint_max_age = laps[laps["Compound"] == compound].groupby(["Driver", "Stint"])["TyreLife"].max()
    if stint_max_age.empty:
        return 20, 2.0  # arbitrary fallback; shouldn't be reachable given MIN_LAPS_PER_COMPOUND
    tyre_life = int(np.percentile(stint_max_age, 90))
    onset_std = float(stint_max_age.std()) if len(stint_max_age) > 1 else 2.0
    return tyre_life, onset_std if onset_std > 0 else 2.0


def _fit_cliff_factor(clean: pd.DataFrame, compound: str, tyre_life: int,
                       pace: float, wear_rate: float, fuel_slope: float) -> tuple[float, bool]:
    """Fits the quadratic post-cliff penalty from laps run past
    `tyre_life` for this compound. Falls back to DEFAULT_CLIFF_FACTOR if
    there isn't enough data past the cliff to fit it reliably.
    """
    subset = clean[(clean["Compound"] == compound) & (clean["TyreLife"] > tyre_life)]
    if len(subset) < MIN_LAPS_PAST_CLIFF:
        return DEFAULT_CLIFF_FACTOR, False

    overage = (subset["TyreLife"] - tyre_life).to_numpy()
    predicted_linear = pace + wear_rate * subset["TyreLife"].to_numpy() + fuel_slope * subset["LapNumber"].to_numpy()
    residual = subset["LapTimeSeconds"].to_numpy() - predicted_linear

    # residual ~= cliff_factor * overage^2 -> least squares through the origin
    denom = float(np.sum(overage ** 4))
    if denom == 0:
        return DEFAULT_CLIFF_FACTOR, False
    cliff_factor = float(np.sum(residual * overage ** 2) / denom)
    if cliff_factor <= 0:
        return DEFAULT_CLIFF_FACTOR, False
    return cliff_factor, True


def _fit_pit_stop_loss(laps: pd.DataFrame) -> tuple[float, float, int]:
    """Estimates total time lost per pit stop as (in-lap time - reference
    pace) + (out-lap time - reference pace), where reference pace is the
    driver's own median clean lap time in the session. This captures the
    full cost of the stop (slowdown into the pits, stationary time, pit
    lane speed limit, out-lap warm-up) without needing exact pit lane
    timing data.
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
            if 0 < loss < 120:  # discards drive-through penalties, red flag stops, data glitches
                losses.append(loss)

    if not losses:
        return FALLBACK_PIT_LOSS_MEAN, FALLBACK_PIT_LOSS_STD, 0
    return float(np.mean(losses)), float(np.std(losses)), len(losses)


def _is_low_confidence(clean: pd.DataFrame, laps: pd.DataFrame, compound: str, n_laps: int) -> bool:
    """Flags a compound's fit as low-confidence when the sample is thin
    enough that the pace/wear numbers shouldn't be trusted at face value —
    too few laps, too narrow an observed tyre-age range (the pace
    intercept is an extrapolation back to age 0, which gets unreliable
    fast if every lap sampled was already well into the stint), or laps
    coming from only one stint (indistinguishable from that one driver's
    personal pace).
    """
    if n_laps < MIN_CONFIDENT_LAPS:
        return True

    subset = clean[clean["Compound"] == compound]
    age_range = subset["TyreLife"].max() - subset["TyreLife"].min()
    if age_range < MIN_TYRE_LIFE_RANGE:
        return True

    n_stints = laps[laps["Compound"] == compound].groupby(["Driver", "Stint"]).ngroups
    return n_stints < MIN_STINTS


def _infer_weather(laps: pd.DataFrame) -> Weather:
    compounds_used = set(laps["Compound"].dropna().unique())
    if "WET" in compounds_used:
        return Weather.WET
    if "INTERMEDIATE" in compounds_used:
        return Weather.DAMP
    return Weather.DRY


def calibrate_from_session(laps: pd.DataFrame, clean: pd.DataFrame) -> SessionCalibration:
    """Build a SessionCalibration from a session's raw and cleaned laps.

    `laps` is used for stint-length and pit-stop detection (which need the
    in/out laps that `clean` deliberately excludes); `clean` is used for
    the degradation regression.
    """
    compound_counts = clean["Compound"].value_counts()
    compound_names = [c for c, count in compound_counts.items() if count >= MIN_LAPS_PER_COMPOUND]
    if not compound_names:
        raise ValueError(
            f"No compound had >= {MIN_LAPS_PER_COMPOUND} clean laps to fit a degradation model from."
        )

    pace, wear, wear_se, fuel_slope, noise_std = _fit_pace_and_wear(clean, compound_names)
    base_lap_time = min(pace.values())

    compounds: dict[str, CompoundFit] = {}
    for name in compound_names:
        tyre_life, onset_std = _tyre_life_stats(laps, name)
        cliff_factor, fitted = _fit_cliff_factor(clean, name, tyre_life, pace[name], wear[name], fuel_slope)
        wear_rate = max(wear[name], 0.0)  # a negative fitted slope isn't physical for this model

        compound = TyreCompound(
            name=name.title(),
            pace_delta=pace[name] - base_lap_time,
            wear_rate=wear_rate,
            tyre_life=tyre_life,
            cliff_factor=cliff_factor,
            wet_suitable=name in ("INTERMEDIATE", "WET"),
        )
        compounds[name] = CompoundFit(
            compound=compound, n_laps=int(compound_counts[name]), cliff_factor_fitted=fitted,
            low_confidence=_is_low_confidence(clean, laps, name, int(compound_counts[name])),
            wear_rate_std=wear_se[name], cliff_onset_std=onset_std,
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
        total_laps=int(laps["LapNumber"].max()),
        compounds=compounds,
    )
