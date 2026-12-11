from strategy.models import RaceConditions, TyreCompound, Weather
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
