from strategy.models import TyreCompound, RaceConditions, Weather
from strategy.degradation import effective_lap_time


def make_conditions(**overrides):
    defaults = dict(race_distance=50, base_lap_time=90.0, pit_stop_loss=22.0)
    defaults.update(overrides)
    return RaceConditions(**defaults)


def test_lap_time_increases_with_age():
    compound = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28)
    conditions = make_conditions()

    early = effective_lap_time(conditions.base_lap_time, compound, age=1, conditions=conditions)
    late = effective_lap_time(conditions.base_lap_time, compound, age=20, conditions=conditions)

    assert late > early


def test_cliff_penalty_kicks_in_past_tyre_life():
    compound = TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20)
    conditions = make_conditions()

    at_life = effective_lap_time(conditions.base_lap_time, compound, age=18, conditions=conditions)
    just_before = effective_lap_time(conditions.base_lap_time, compound, age=17, conditions=conditions)
    well_past = effective_lap_time(conditions.base_lap_time, compound, age=25, conditions=conditions)

    step_before_cliff = at_life - just_before
    step_well_past_cliff = well_past - effective_lap_time(conditions.base_lap_time, compound, age=24, conditions=conditions)

    # Once past tyre_life, each extra lap should cost more than a lap did
    # before the cliff (the penalty term is quadratic in overage).
    assert step_well_past_cliff > step_before_cliff


def test_unsuitable_compound_is_penalised_in_the_wet():
    slick = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, wet_suitable=False)
    wet_tyre = TyreCompound("Wet", pace_delta=7.0, wear_rate=0.04, tyre_life=35, wet_suitable=True)
    conditions = make_conditions(weather=Weather.WET)

    slick_time = effective_lap_time(conditions.base_lap_time, slick, age=1, conditions=conditions)
    wet_time = effective_lap_time(conditions.base_lap_time, wet_tyre, age=1, conditions=conditions)

    assert slick_time > wet_time
