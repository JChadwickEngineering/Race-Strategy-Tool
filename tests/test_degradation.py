import pytest

from strategy.degradation import (
    UNSUITABLE_COMPOUND_PENALTY,
    effective_lap_time,
    mismatch_penalty,
    stint_time,
    wear_multiplier,
)
from strategy.models import RaceConditions, TyreCompound, Weather


def make_conditions(**overrides):
    defaults = {"race_distance": 50, "base_lap_time": 90.0, "pit_stop_loss": 22.0}
    defaults.update(overrides)
    return RaceConditions(**defaults)


def test_lap_time_increases_with_age():
    compound = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28)
    conditions = make_conditions()

    early = effective_lap_time(compound, age=1, conditions=conditions)
    late = effective_lap_time(compound, age=20, conditions=conditions)

    assert late > early


def test_cliff_penalty_kicks_in_past_tyre_life():
    compound = TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20)
    conditions = make_conditions()

    def lap(age):
        return effective_lap_time(compound, age=age, conditions=conditions)

    step_before_cliff = lap(18) - lap(17)
    step_well_past_cliff = lap(25) - lap(24)

    # The penalty is quadratic in laps past tyre_life, so each extra lap
    # past the cliff costs more than a lap before it did.
    assert step_well_past_cliff > step_before_cliff


def test_unsuitable_compound_is_penalised_in_the_wet():
    slick = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, wet_suitable=False)
    wet_tyre = TyreCompound("Wet", pace_delta=7.0, wear_rate=0.04, tyre_life=35, wet_suitable=True)
    conditions = make_conditions(weather=Weather.WET)

    slick_time = effective_lap_time(slick, age=1, conditions=conditions)
    wet_time = effective_lap_time(wet_tyre, age=1, conditions=conditions)

    assert slick_time > wet_time


def test_mismatch_penalty_applies_both_ways():
    slick = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, wet_suitable=False)
    wet_tyre = TyreCompound("Wet", pace_delta=7.0, wear_rate=0.04, tyre_life=35, wet_suitable=True)
    dry = make_conditions(weather=Weather.DRY)
    wet = make_conditions(weather=Weather.WET)

    assert mismatch_penalty(slick, dry) == 0.0
    assert mismatch_penalty(wet_tyre, wet) == 0.0
    assert mismatch_penalty(slick, wet) == UNSUITABLE_COMPOUND_PENALTY
    assert mismatch_penalty(wet_tyre, dry) == UNSUITABLE_COMPOUND_PENALTY


def test_wear_multiplier_combines_weather_and_track_temperature():
    conditions = make_conditions(weather=Weather.DAMP, track_temp_multiplier=1.5)

    assert wear_multiplier(conditions) == pytest.approx(1.3 * 1.5)


def test_stint_time_sums_each_lap():
    compound = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28)
    conditions = make_conditions()

    expected = sum(effective_lap_time(compound, age, conditions) for age in range(10))

    assert stint_time(compound, 10, conditions) == pytest.approx(expected)
