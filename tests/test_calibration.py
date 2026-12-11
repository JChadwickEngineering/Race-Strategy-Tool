"""Tests for the calibration fit.

Most tests use a trimmed set of real laps (2023 Bahrain GP, 5 drivers) saved
in tests/fixtures/, so they run without network access. One test uses
synthetic laps with known parameters.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.fastf1_loader import clean_laps
from calibration.fit import (
    ASSUMED_CLIFF_ONSET_STD_FRACTION,
    MIN_LAPS_PER_COMPOUND,
    _fit_pace_and_wear,
    _stint_wear_spread,
    calibrate_from_session,
)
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

    # Soft is the fastest compound, so its pace_delta is 0 by construction.
    assert hard.pace_delta > soft.pace_delta
    # Both wear rates should be positive and in a plausible range. Five
    # drivers is too little data to assert that soft wears faster than hard.
    # test_fit_recovers_known_parameters_from_synthetic_data checks the fit
    # against known values instead.
    assert 0.0 < soft.wear_rate < 0.5
    assert 0.0 < hard.wear_rate < 0.5


def test_fit_recovers_known_parameters_from_synthetic_data():
    """Fit noiseless laps built from known pace, wear rates and fuel slope.

    The fit should return those values exactly. This shows it separates fuel
    burn-off from tyre wear, which the real data cannot show on its own.
    """
    true_pace = {"SOFT": 90.0, "HARD": 91.0}
    true_wear = {"SOFT": 0.10, "HARD": 0.03}
    true_fuel_slope = -0.05

    rows = []
    for compound, pace in true_pace.items():
        wear = true_wear[compound]
        for lap_number in range(1, 31):
            age = (lap_number - 1) % 20  # not linear in lap_number, so the fuel term can be told apart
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
    # With no noise the coefficients are exact, so their standard errors are about 0.
    assert wear_se["SOFT"] < 1e-6
    assert wear_se["HARD"] < 1e-6


def test_wear_rate_standard_error_is_positive_on_real_noisy_data(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    for fit in calibration.compounds.values():
        assert fit.wear_rate_se > 0.0
        assert fit.wear_rate_std >= 0.0


def stint_frame(slopes, laps_per_stint=15, noise_std=0.0, seed=0):
    """Laps for one compound, one stint per driver, each with its own wear rate and pace offset."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, slope in enumerate(slopes):
        for age in range(1, laps_per_stint + 1):
            rows.append({
                "Driver": f"D{i}", "Stint": 1.0, "Compound": "SOFT", "TyreLife": float(age),
                "LapNumber": float(age + 5 * i),
                "LapTimeSeconds": 90.0 + 0.3 * i + slope * age + rng.normal(0.0, noise_std),
            })
    return pd.DataFrame(rows)


def test_stint_wear_spread_recovers_known_spread_without_noise():
    slopes = [0.04, 0.07, 0.10, 0.13, 0.16]
    spread = _stint_wear_spread(stint_frame(slopes), "SOFT", fuel_slope=0.0)

    assert spread is not None
    std, n_stints = spread
    assert n_stints == 5
    assert std == pytest.approx(np.std(slopes, ddof=1), rel=1e-6)


def test_stint_wear_spread_ignores_the_noise_in_each_stint_slope():
    # Every stint has the same true wear rate, so the spread between tyres is 0.
    # Lap noise still makes the fitted slopes differ. That must not be reported as spread.
    same = stint_frame([0.08] * 12, noise_std=0.4, seed=3)
    spread = _stint_wear_spread(same, "SOFT", fuel_slope=0.0)
    assert spread is not None
    assert spread[0] < 0.01

    # A real spread of 0.03 is still found through the same noise.
    true_slopes = list(0.08 + 0.03 * np.random.default_rng(4).standard_normal(12))
    spread = _stint_wear_spread(stint_frame(true_slopes, noise_std=0.4, seed=3), "SOFT", fuel_slope=0.0)
    assert spread is not None
    assert 0.015 < spread[0] < 0.05


def test_stint_wear_spread_removes_the_fuel_trend():
    # Every stint wears at 0.10 s per lap of age. The lap number advances at a
    # different rate in each stint, so the fuel term of -0.05 s per lap number
    # bends each stint's slope by a different amount. With the fuel slope
    # supplied the stints agree. With it left at 0 they do not.
    rows = []
    for i in range(4):
        for age in range(1, 16):
            lap_number = float(age * (i + 1))
            rows.append({
                "Driver": f"D{i}", "Stint": 1.0, "Compound": "SOFT", "TyreLife": float(age),
                "LapNumber": lap_number, "LapTimeSeconds": 90.0 + 0.10 * age - 0.05 * lap_number,
            })
    frame = pd.DataFrame(rows)

    corrected = _stint_wear_spread(frame, "SOFT", fuel_slope=-0.05)
    uncorrected = _stint_wear_spread(frame, "SOFT", fuel_slope=0.0)

    assert corrected is not None and uncorrected is not None
    assert corrected[0] == pytest.approx(0.0, abs=1e-9)
    assert uncorrected[0] > 0.01


def test_stint_wear_spread_needs_enough_stints_and_laps():
    assert _stint_wear_spread(stint_frame([0.05, 0.10]), "SOFT", fuel_slope=0.0) is None
    assert _stint_wear_spread(stint_frame([0.05, 0.10, 0.15], laps_per_stint=4), "SOFT", fuel_slope=0.0) is None


def test_base_lap_time_is_a_realistic_lap_time(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    lap_times = clean["LapTimeSeconds"]

    # The pace intercept at lap 0 would sit about a race's worth of fuel above this.
    assert lap_times.min() < calibration.base_lap_time < lap_times.max()


def test_to_uncertainty_keys_by_titlecased_compound_name(laps, clean):
    calibration = calibrate_from_session(laps, clean)
    uncertainty = calibration.to_uncertainty()

    for fit in calibration.compounds.values():
        comp_unc = uncertainty.compounds[fit.compound.name]
        assert comp_unc.wear_rate_std == pytest.approx(fit.wear_rate_std)
        assert comp_unc.cliff_onset_std == pytest.approx(fit.cliff_onset_std)
    assert uncertainty.lap_time_noise_std == pytest.approx(calibration.lap_time_noise_std)
    assert uncertainty.pit_stop_std == pytest.approx(calibration.pit_stop_loss_std)


def test_fuel_effect_is_negative(laps, clean):
    # Laps get quicker as fuel burns off. A positive slope would mean the
    # fuel term is absorbing something else.
    calibration = calibrate_from_session(laps, clean)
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


def test_cliff_onset_spread_is_an_assumed_fraction_when_the_cliff_was_not_fitted(laps, clean):
    calibration = calibrate_from_session(laps, clean)

    for fit in calibration.compounds.values():
        assert not fit.cliff_factor_fitted  # the fixture has too few laps past the cliff
        assert fit.cliff_onset_std == pytest.approx(ASSUMED_CLIFF_ONSET_STD_FRACTION * fit.compound.tyre_life)
