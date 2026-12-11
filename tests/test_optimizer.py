import pytest

from strategy.degradation import effective_lap_time
from strategy.models import RaceConditions, RaceState, TyreCompound, Weather
from strategy.optimizer import optimize_strategy

SOFT = TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20)
MEDIUM = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, cliff_factor=0.15)
HARD = TyreCompound("Hard", pace_delta=0.5, wear_rate=0.04, tyre_life=40, cliff_factor=0.10)


def test_results_are_sorted_by_total_time():
    conditions = RaceConditions(race_distance=58, base_lap_time=90.0, pit_stop_loss=22.0, max_stops=3)
    results = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=5)

    assert len(results) > 1
    times = [r.total_time for r in results]
    assert times == sorted(times)


def test_stints_sum_to_race_distance():
    conditions = RaceConditions(race_distance=58, base_lap_time=90.0, pit_stop_loss=22.0, max_stops=3)
    results = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=5)

    for result in results:
        assert sum(s.length for s in result.stints) == conditions.race_distance


def test_mandatory_compound_rule_is_enforced_on_dry_races():
    conditions = RaceConditions(
        race_distance=58, base_lap_time=90.0, pit_stop_loss=22.0,
        weather=Weather.DRY, max_stops=3, enforce_compound_rule=True,
    )
    results = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=5)

    for result in results:
        compounds_used = {s.compound.name for s in result.stints}
        assert len(compounds_used) >= 2


def test_respects_max_stops():
    conditions = RaceConditions(
        race_distance=58, base_lap_time=90.0, pit_stop_loss=22.0,
        max_stops=1, enforce_compound_rule=False,
    )
    results = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=5)

    for result in results:
        assert result.stops <= 1


def test_returns_nothing_when_no_strategy_covers_the_distance():
    # With no stops, one stint must cover all 58 laps. Soft can run at most
    # 18 + 15 = 33 laps, so there is no valid strategy.
    conditions = RaceConditions(
        race_distance=58, base_lap_time=90.0, pit_stop_loss=22.0,
        max_stops=0, enforce_compound_rule=False,
    )

    assert optimize_strategy(conditions, [SOFT], top_n=5) == []


def make_conditions(**overrides):
    defaults = {"race_distance": 58, "base_lap_time": 90.0, "pit_stop_loss": 22.0, "max_stops": 3}
    defaults.update(overrides)
    return RaceConditions(**defaults)


def test_state_plan_covers_the_remaining_laps():
    conditions = make_conditions()
    state = RaceState(laps_completed=20, current_compound="Medium", tyre_age=12, stops_made=1,
                      compounds_used=("Soft",))

    results = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=5, state=state)

    assert results
    for result in results:
        assert sum(s.length for s in result.stints) == 38
        assert result.stints[0].start_lap == 21
        assert result.stops <= conditions.max_stops - state.stops_made


def test_state_plan_continues_the_current_tyre_when_it_has_life_left():
    conditions = make_conditions()
    state = RaceState(laps_completed=20, current_compound="Hard", tyre_age=5, stops_made=0,
                      compounds_used=("Soft",))

    best = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=1, state=state)[0]

    assert not best.pit_before_first_stint
    assert best.stints[0].compound.name == "Hard"
    assert best.stints[0].start_age == 5


def test_state_plan_pits_at_once_when_the_current_tyre_is_spent():
    # Soft can run to 18 + 15 = 33 laps. At age 33 it cannot run another.
    conditions = make_conditions()
    state = RaceState(laps_completed=33, current_compound="Soft", tyre_age=33, stops_made=0,
                      compounds_used=("Soft",))

    best = optimize_strategy(conditions, [SOFT, MEDIUM, HARD], top_n=1, state=state)[0]

    assert best.pit_before_first_stint
    assert best.stints[0].start_age == 0
    assert best.stops >= 1
    assert best.compound_sequence.startswith("Pit now -> ")


def test_state_plan_remaining_time_matches_the_full_race_optimum():
    # The full-race optimum starts a first stint of at least 5 laps, so from
    # lap 5 on that tyre the best remaining plan must finish the same race.
    conditions = make_conditions()
    compounds = [SOFT, MEDIUM, HARD]
    full = optimize_strategy(conditions, compounds, top_n=1)[0]
    first = full.stints[0]
    assert first.length >= 5

    state = RaceState(laps_completed=5, current_compound=first.compound.name, tyre_age=5)
    remaining = optimize_strategy(conditions, compounds, top_n=1, state=state)[0]

    elapsed = sum(effective_lap_time(first.compound, age, conditions) for age in range(5))
    assert elapsed + remaining.total_time == pytest.approx(full.total_time)


def test_state_plan_counts_earlier_compounds_for_the_two_compound_rule():
    # A 60 s stop makes running to the flag best, unless the rule forces a stop.
    conditions = make_conditions(race_distance=40, pit_stop_loss=60.0)
    compounds = [SOFT, MEDIUM, HARD]
    one_compound_so_far = RaceState(laps_completed=10, current_compound="Hard", tyre_age=10)
    two_compounds_so_far = RaceState(laps_completed=10, current_compound="Hard", tyre_age=10,
                                     compounds_used=("Soft",))

    must_change = optimize_strategy(conditions, compounds, top_n=5, state=one_compound_so_far)
    free = optimize_strategy(conditions, compounds, top_n=5, state=two_compounds_so_far)

    # The tyre on the car counts even when the plan pits at once and leaves it out of the stint list.
    for result in must_change:
        assert len({s.compound.name for s in result.stints} | {"Hard"}) >= 2
    assert free[0].stops == 0
    assert free[0].total_time < must_change[0].total_time


@pytest.mark.parametrize("state", [
    RaceState(laps_completed=58, current_compound="Soft", tyre_age=10),
    RaceState(laps_completed=10, current_compound="Soft", tyre_age=11),
    RaceState(laps_completed=10, current_compound="Soft", tyre_age=5, stops_made=4),
    RaceState(laps_completed=10, current_compound="Slick", tyre_age=5),
    RaceState(laps_completed=10, current_compound="Soft", tyre_age=5, compounds_used=("Slick",)),
])
def test_inconsistent_state_is_rejected(state):
    with pytest.raises(ValueError):
        optimize_strategy(make_conditions(), [SOFT, MEDIUM, HARD], state=state)
