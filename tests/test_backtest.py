import numpy as np
import pandas as pd
import pytest

from calibration.backtest import (
    MAX_STOPS_IN_BACKTEST,
    cross_session,
    leave_one_driver_out,
    run_backtest,
    strategy_backtest,
)
from calibration.fastf1_loader import clean_laps
from calibration.fit import calibrate_from_session
from tests.test_calibration import FIXTURE_PATH


@pytest.fixture(scope="module")
def laps():
    return pd.read_pickle(FIXTURE_PATH)


@pytest.fixture(scope="module")
def clean(laps):
    return clean_laps(laps)


def synthetic_session(n_drivers=4, wear=None, pace=None, fuel_slope=-0.05, driver_offsets=None):
    """Noiseless laps with known pace, wear and fuel. Drivers start their stints at different laps."""
    wear = wear or {"SOFT": 0.10, "HARD": 0.03}
    pace = pace or {"SOFT": 90.0, "HARD": 91.0}
    rows = []
    for d in range(n_drivers):
        offset = (driver_offsets or [0.4 * d] * n_drivers)[d]
        for lap_number in range(1, 41):
            compound = "SOFT" if lap_number <= 20 else "HARD"
            age = (lap_number - 1) % 20 + d  # a different age pattern for every driver
            rows.append({
                "Driver": f"D{d}", "Compound": compound, "LapNumber": float(lap_number), "TyreLife": float(age),
                "LapTimeSeconds": pace[compound] + wear[compound] * age + fuel_slope * lap_number + offset,
            })
    return pd.DataFrame(rows)


def test_leave_one_driver_out_is_exact_on_noiseless_synthetic_laps():
    # Each driver has its own pace offset, which no fit on the others can know.
    score = leave_one_driver_out(synthetic_session())

    assert score.n_laps == 4 * 40
    assert score.rmse_model_offset == pytest.approx(0.0, abs=1e-6)
    assert score.rmse_no_wear_offset > 0.1


def test_removing_the_driver_offset_never_raises_the_error(clean):
    score = leave_one_driver_out(clean)

    assert score.rmse_model_offset <= score.rmse_model + 1e-12
    assert score.rmse_no_wear_offset <= score.rmse_no_wear + 1e-12


def test_tyre_wear_term_improves_lap_prediction_on_real_data(clean):
    score = leave_one_driver_out(clean)

    assert score.n_laps > 100
    assert score.rmse_model < score.rmse_no_wear


def test_cross_session_predicts_a_session_with_different_pace():
    train = synthetic_session(driver_offsets=[0.0, 0.0, 0.0, 0.0])
    test = synthetic_session(pace={"SOFT": 88.0, "HARD": 89.0}, driver_offsets=[0.0, 0.0, 0.0, 0.0])

    score = cross_session(train, test)

    # The whole field is 2 s quicker. That is one offset for the drivers, so
    # it vanishes when each driver's mean error is removed. The wear and fuel terms are exact.
    assert score.rmse_model == pytest.approx(2.0, abs=1e-6)
    assert score.rmse_model_offset == pytest.approx(0.0, abs=1e-6)


def test_cross_session_rejects_sessions_with_no_shared_compound():
    train = synthetic_session()
    test = synthetic_session()
    test["Compound"] = "MEDIUM"

    with pytest.raises(ValueError):
        cross_session(train, test)


def test_strategy_backtest_prices_real_plans(laps, clean):
    calibration = calibrate_from_session(laps, clean)

    score = strategy_backtest(laps, calibration)

    assert score is not None
    assert score.optimal_stops <= MAX_STOPS_IN_BACKTEST
    assert score.plans
    for plan in score.plans:
        assert plan.stops <= MAX_STOPS_IN_BACKTEST
        assert plan.regret >= -1e-6  # no real plan can beat the model's own optimum
        assert plan.predicted_time == pytest.approx(score.optimal_time + plan.regret)
    # Drivers who did not finish every lap are left out. The fixture has five drivers and one retired.
    assert len(score.plans) < laps["Driver"].nunique()


def test_run_backtest_combines_the_checks(laps, clean):
    report = run_backtest(laps, clean)

    assert report.calibration.total_laps == 57
    assert report.lap_prediction.n_laps > 0
    assert report.strategy is not None
    assert np.isfinite(report.strategy.mean_time_error)
