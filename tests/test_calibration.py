"""Tests the calibration fit against a trimmed, real FastF1 lap dataset
(2023 Bahrain GP, 5 drivers) saved offline in tests/fixtures/ — no network
access required to run these.
"""

from pathlib import Path

import pandas as pd
import pytest

from calibration.fastf1_loader import clean_laps
from calibration.fit import calibrate_from_session, MIN_LAPS_PER_COMPOUND
from strategy.models import Weather

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bahrain_2023_race_laps.pkl"


@pytest.fixture(scope="module")
def laps():
    return pd.read_pickle(FIXTURE_PATH)


@pytest.fixture(scope="module")
def clean(laps):
    return clean_laps(laps)


def test_clean_laps_drops_pit_and_inaccurate_laps(laps, clean):
    assert len(clean) < len(laps)
    assert clean["PitInTime"].isna().all()
    assert clean["PitOutTime"].isna().all()
    assert clean["IsAccurate"].all()


def test_calibration_fits_both_compounds_present(laps, clean):
    calibration = calibrate_from_session(laps, clean)

    assert set(calibration.compounds) == {"SOFT", "HARD"}
    for fit in calibration.compounds.values():
        assert fit.n_laps >= MIN_LAPS_PER_COMPOUND


def test_fitted_compounds_are_physically_plausible(laps, clean):
    calibration = calibrate_from_session(laps, clean)

    soft = calibration.compounds["SOFT"].compound
    hard = calibration.compounds["HARD"].compound

    # Soft is the reference (fastest) compound at zero pace_delta by
    # construction; hard should be slower when fresh.
    assert hard.pace_delta > soft.pace_delta
    # Wear rates should both be positive (lap time gets worse with age) and
    # within a plausible range for an F1 stint — but with only 5 drivers'
    # worth of one race, there isn't enough data to reliably assert soft
    # degrades *faster* than hard; that's checked against known ground
    # truth in test_fit_recovers_known_parameters_from_synthetic_data below.
    assert 0.0 < soft.wear_rate < 0.5
    assert 0.0 < hard.wear_rate < 0.5


def test_fit_recovers_known_parameters_from_synthetic_data():
    """Correctness check for the regression itself: fabricate noiseless lap
    data with known ground-truth pace, wear rate and fuel slope, and verify
    the combined OLS fit recovers them exactly. This is what proves the fit
    correctly separates fuel burn-off from tyre wear, which the real-data
    tests above can't isolate on their own.
    """
    from calibration.fit import _fit_pace_and_wear

    true_pace = {"SOFT": 90.0, "HARD": 91.0}
    true_wear = {"SOFT": 0.10, "HARD": 0.03}
    true_fuel_slope = -0.05

    rows = []
    for compound, pace in true_pace.items():
        wear = true_wear[compound]
        for lap_number in range(1, 31):
            age = (lap_number - 1) % 20  # non-linear in lap_number, so distinguishable from the fuel term
            lap_time = pace + wear * age + true_fuel_slope * lap_number
            rows.append({
                "Compound": compound, "LapNumber": float(lap_number),
                "TyreLife": float(age), "LapTimeSeconds": lap_time,
            })
    synthetic = pd.DataFrame(rows)

    pace, wear, wear_se, fuel_slope, residual_std = _fit_pace_and_wear(synthetic, ["SOFT", "HARD"])

    assert pace["SOFT"] == pytest.approx(true_pace["SOFT"], abs=1e-6)
    assert pace["HARD"] == pytest.approx(true_pace["HARD"], abs=1e-6)
    assert wear["SOFT"] == pytest.approx(true_wear["SOFT"], abs=1e-6)
    assert wear["HARD"] == pytest.approx(true_wear["HARD"], abs=1e-6)
    assert fuel_slope == pytest.approx(true_fuel_slope, abs=1e-6)
    assert residual_std < 1e-6
    # With zero noise the coefficients are exactly determined, so their
    # standard errors should collapse to ~0 too.
    assert wear_se["SOFT"] < 1e-6
    assert wear_se["HARD"] < 1e-6


def test_wear_rate_std_is_positive_on_real_noisy_data(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    for fit in calibration.compounds.values():
        assert fit.wear_rate_std > 0.0


def test_to_uncertainty_keys_by_titlecased_compound_name(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    uncertainty = calibration.to_uncertainty()

    for fit in calibration.compounds.values():
        comp_unc = uncertainty.compounds[fit.compound.name]
        assert comp_unc.wear_rate_std == pytest.approx(fit.wear_rate_std)
        assert comp_unc.cliff_onset_std == pytest.approx(fit.cliff_onset_std)
    assert uncertainty.lap_time_noise_std == pytest.approx(calibration.lap_time_noise_std)
    assert uncertainty.pit_stop_std == pytest.approx(calibration.pit_stop_loss_std)


def test_fuel_effect_is_negative():
    # Laps should get quicker through the race as fuel burns off — a
    # sanity check that the fuel term isn't just absorbing noise.
    laps_df = pd.read_pickle(FIXTURE_PATH)
    clean_df = clean_laps(laps_df)
    calibration = calibrate_from_session(laps_df, clean_df)
    assert calibration.fuel_effect_s_per_lap < 0


def test_pit_stop_loss_is_positive_and_plausible(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    assert calibration.n_pit_stops > 0
    assert 10.0 < calibration.pit_stop_loss_mean < 40.0


def test_weather_inferred_dry_when_only_slicks_used(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    assert calibration.weather == Weather.DRY


def test_raises_when_no_compound_has_enough_laps(laps):
    tiny = laps.head(3).copy()
    tiny_clean = clean_laps(tiny)
    with pytest.raises(ValueError):
        calibrate_from_session(tiny, tiny_clean)
