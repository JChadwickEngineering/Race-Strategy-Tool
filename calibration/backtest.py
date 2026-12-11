"""Checks of how well the calibrated model predicts real races.

Two checks, both on cleaned FastF1 laps:

1. Lap time prediction on laps the fit has not seen. `leave_one_driver_out`
   fits on every driver but one and predicts the held-out driver's laps.
   `cross_session` fits on one session and predicts another, such as last
   year's race at the same track. Each is scored against a model with no tyre
   wear term, to show whether the wear term helps.

2. Strategy plausibility, in `strategy_backtest`. Every driver's real stint
   plan is priced with the fitted model and compared with the model's own
   optimum. A real plan that the model thinks is far slower than its optimum
   is a sign the model is missing something the teams know.

Neither check proves a recommendation would have won a race. Safety cars, car
pace differences, traffic and driver management all sit in the errors.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy.degradation import stint_time
from strategy.models import RaceConditions, TyreCompound
from strategy.optimizer import optimize_strategy

from .fit import MIN_LAPS_PER_COMPOUND, SessionCalibration, _fit_pace_and_wear, calibrate_from_session

MAX_STOPS_IN_BACKTEST = 3


@dataclass
class LapPredictionScore:
    """Root mean square error (s) of lap time predictions on unseen laps.

    The `_offset` figures remove each driver's mean error first. That strips
    out car and driver pace, which the model cannot know for an unseen driver,
    and leaves the error from the tyre and fuel terms.
    """
    n_laps: int
    rmse_model: float
    rmse_no_wear: float
    rmse_model_offset: float
    rmse_no_wear_offset: float


@dataclass
class PlanScore:
    driver: str
    plan: str                # e.g. "Soft 14 / Hard 43"
    stops: int
    actual_time: float       # s, sum of every lap time
    predicted_time: float    # s, the fitted model's price for this plan
    regret: float            # s, predicted_time minus the model's optimum


@dataclass
class StrategyScore:
    plans: list[PlanScore]
    optimal_plan: str
    optimal_stops: int
    optimal_time: float
    mean_time_error: float   # mean of actual minus predicted over the plans, in s


@dataclass
class BacktestReport:
    calibration: SessionCalibration
    lap_prediction: LapPredictionScore
    strategy: StrategyScore | None
    notes: list[str] = field(default_factory=list)


def _fit_no_wear(train: pd.DataFrame, names: list[str]) -> tuple[dict[str, float], float]:
    """Fit lap time = pace[c] + fuel_slope * lap_number, with no tyre wear term."""
    X = np.zeros((len(train), len(names) + 1))
    for i, name in enumerate(names):
        X[(train["Compound"] == name).to_numpy(), i] = 1.0
    X[:, -1] = train["LapNumber"].to_numpy()
    coeffs, *_ = np.linalg.lstsq(X, train["LapTimeSeconds"].to_numpy(), rcond=None)
    return {name: float(coeffs[i]) for i, name in enumerate(names)}, float(coeffs[-1])


def _prediction_errors(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame | None:
    """Errors (actual minus predicted) on `test` laps for the full model and the no-wear model.

    Only compounds with enough laps in `train` are predicted. Returns None if there are none.
    """
    counts = train["Compound"].value_counts()
    names = [c for c, n in counts.items() if n >= MIN_LAPS_PER_COMPOUND]
    test = test[test["Compound"].isin(names)]
    if not names or test.empty:
        return None

    pace, wear, _wear_se, fuel_slope, _noise = _fit_pace_and_wear(train, names)
    pace_nw, fuel_nw = _fit_no_wear(train, names)

    compound = test["Compound"]
    lap_number = test["LapNumber"].to_numpy()
    actual = test["LapTimeSeconds"].to_numpy()
    tyre_age = test["TyreLife"].to_numpy()
    model = compound.map(pace).to_numpy() + fuel_slope * lap_number + compound.map(wear).to_numpy() * tyre_age
    no_wear = compound.map(pace_nw).to_numpy() + fuel_nw * lap_number
    return pd.DataFrame({"Driver": test["Driver"].to_numpy(), "model": actual - model, "no_wear": actual - no_wear})


def _score(errors: pd.DataFrame) -> LapPredictionScore:
    def rmse(values):
        return float(np.sqrt(np.mean(np.square(values))))

    by_driver = errors.groupby("Driver")[["model", "no_wear"]]
    centred = errors[["model", "no_wear"]] - by_driver.transform("mean")
    return LapPredictionScore(
        n_laps=len(errors),
        rmse_model=rmse(errors["model"]), rmse_no_wear=rmse(errors["no_wear"]),
        rmse_model_offset=rmse(centred["model"]), rmse_no_wear_offset=rmse(centred["no_wear"]),
    )


def leave_one_driver_out(clean: pd.DataFrame) -> LapPredictionScore:
    """Fit on all drivers but one, predict that driver's laps, repeat for every driver.

    Raises ValueError if no driver could be predicted.
    """
    parts = []
    for driver in clean["Driver"].unique():
        errors = _prediction_errors(clean[clean["Driver"] != driver], clean[clean["Driver"] == driver])
        if errors is not None:
            parts.append(errors)
    if not parts:
        raise ValueError("No driver could be predicted from the other drivers' laps.")
    return _score(pd.concat(parts, ignore_index=True))


def cross_session(train_clean: pd.DataFrame, test_clean: pd.DataFrame) -> LapPredictionScore:
    """Fit on one session and predict another, such as last year's race at the same track.

    Raises ValueError if the training session has no compound in common with the test session.
    """
    errors = _prediction_errors(train_clean, test_clean)
    if errors is None:
        raise ValueError("The training session has no compound with enough laps that also appears in the test session.")
    return _score(errors)


def _actual_plans(laps: pd.DataFrame, total_laps: int, fitted: dict[str, TyreCompound]):
    """Yield (driver, [(compound, length), ...], actual time) for drivers who ran every lap on fitted compounds."""
    for driver, driver_laps in laps.groupby("Driver"):
        driver_laps = driver_laps.sort_values("LapNumber")
        if len(driver_laps) != total_laps or driver_laps["LapTime"].isna().any():
            continue
        by_stint = driver_laps.groupby(["Stint", "Compound"], sort=True)
        stints = [(compound, len(stint)) for (_, compound), stint in by_stint]
        if any(compound not in fitted for compound, _ in stints):
            continue
        yield driver, stints, float(driver_laps["LapTime"].dt.total_seconds().sum())


def strategy_backtest(laps: pd.DataFrame, calibration: SessionCalibration) -> StrategyScore | None:
    """Price each driver's real stint plan with the fitted model and compare it with the model's optimum.

    Returns None if no driver ran a complete race on fitted compounds, or the
    optimiser finds no strategy.
    """
    compounds = {name: fit.compound for name, fit in calibration.compounds.items()}
    conditions = RaceConditions(
        race_distance=calibration.total_laps, base_lap_time=calibration.base_lap_time,
        pit_stop_loss=calibration.pit_stop_loss_mean, weather=calibration.weather,
        max_stops=MAX_STOPS_IN_BACKTEST,
    )
    best = optimize_strategy(conditions, list(compounds.values()), top_n=1)
    if not best:
        return None
    optimum = best[0]

    plans = []
    for driver, stints, actual_time in _actual_plans(laps, calibration.total_laps, compounds):
        predicted = sum(stint_time(compounds[c], length, conditions) for c, length in stints)
        predicted += (len(stints) - 1) * conditions.pit_stop_loss
        plans.append(PlanScore(
            driver=driver, plan=" / ".join(f"{compounds[c].name} {length}" for c, length in stints),
            stops=len(stints) - 1, actual_time=actual_time, predicted_time=predicted,
            regret=predicted - optimum.total_time,
        ))
    if not plans:
        return None

    return StrategyScore(
        plans=plans,
        optimal_plan=" / ".join(f"{s.compound.name} {s.length}" for s in optimum.stints),
        optimal_stops=optimum.stops, optimal_time=optimum.total_time,
        mean_time_error=float(np.mean([p.actual_time - p.predicted_time for p in plans])),
    )


def run_backtest(laps: pd.DataFrame, clean: pd.DataFrame) -> BacktestReport:
    """Calibrate on a session and run both checks on it."""
    calibration = calibrate_from_session(laps, clean)
    notes = [f"{fit.compound.name}: low confidence fit ({fit.n_laps} laps)"
             for fit in calibration.compounds.values() if fit.low_confidence]
    return BacktestReport(
        calibration=calibration,
        lap_prediction=leave_one_driver_out(clean),
        strategy=strategy_backtest(laps, calibration),
        notes=notes,
    )
