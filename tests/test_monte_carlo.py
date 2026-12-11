import numpy as np

from strategy.degradation import stint_time
from strategy.models import RaceConditions, Stint, StrategyResult, TyreCompound
from strategy.monte_carlo import compare_strategies, simulate_strategy, undercut_probability
from strategy.uncertainty import CompoundUncertainty, RaceUncertainty

MEDIUM = TyreCompound("Medium", pace_delta=0.0, wear_rate=0.06, tyre_life=28, cliff_factor=0.15)
HARD = TyreCompound("Hard", pace_delta=0.5, wear_rate=0.04, tyre_life=40, cliff_factor=0.10)
SOFT = TyreCompound("Soft", pace_delta=-0.6, wear_rate=0.09, tyre_life=18, cliff_factor=0.20)


def make_conditions(**overrides):
    defaults = {"race_distance": 40, "base_lap_time": 90.0, "pit_stop_loss": 22.0}
    defaults.update(overrides)
    return RaceConditions(**defaults)


def test_zero_uncertainty_matches_deterministic_model():
    conditions = make_conditions()
    strategy = StrategyResult(
        stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)],
        total_time=0, stops=1,
    )
    zero_uncertainty = RaceUncertainty(lap_time_noise_std=0.0, pit_stop_std=0.0)

    times = simulate_strategy(strategy, conditions, zero_uncertainty, n_sims=50, seed=1)

    expected = (
        stint_time(MEDIUM, 20, conditions)
        + conditions.pit_stop_loss
        + stint_time(HARD, 20, conditions)
    )
    assert np.allclose(times, expected, atol=1e-6)


def test_uncertainty_produces_spread():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 40, 1)], total_time=0, stops=0)
    uncertainty = RaceUncertainty(
        lap_time_noise_std=0.3, pit_stop_std=1.0,
        compounds={"Medium": CompoundUncertainty(wear_rate_std=0.01, cliff_onset_std=2.0)},
    )

    times = simulate_strategy(strategy, conditions, uncertainty, n_sims=3000, seed=2)

    assert np.std(times) > 1.0


def test_same_seed_gives_same_result():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)], total_time=0, stops=1)
    uncertainty = RaceUncertainty(lap_time_noise_std=0.3, pit_stop_std=1.0)

    first = simulate_strategy(strategy, conditions, uncertainty, n_sims=100, seed=7)
    second = simulate_strategy(strategy, conditions, uncertainty, n_sims=100, seed=7)

    assert np.array_equal(first, second)


def test_faster_strategy_wins_more_often():
    conditions = make_conditions()
    # Fast: three short soft stints, never near the cliff.
    fast = StrategyResult(stints=[Stint(SOFT, 15, 1), Stint(SOFT, 15, 16), Stint(SOFT, 10, 31)], total_time=0, stops=2)
    # Slow: a single hard stint that runs to the end of the race.
    slow = StrategyResult(stints=[Stint(HARD, 40, 1)], total_time=0, stops=0)
    uncertainty = RaceUncertainty(lap_time_noise_std=0.2, pit_stop_std=1.0)

    comparison = compare_strategies(fast, slow, conditions, uncertainty, n_sims=2000, seed=3)

    assert 0.0 <= comparison.win_probability_a <= 1.0
    assert comparison.win_probability_a > 0.5


def test_undercut_probability_increases_with_defender_tyre_age():
    conditions = make_conditions()
    uncertainty = RaceUncertainty(lap_time_noise_std=0.2, pit_stop_std=1.0)

    fresh_defender = undercut_probability(
        old_compound=MEDIUM, attacker_compound=MEDIUM, defender_compound=MEDIUM,
        tyre_age_at_pit=2, conditions=conditions, uncertainty=uncertainty,
        n_sims=3000, seed=4,
    )
    worn_defender = undercut_probability(
        old_compound=MEDIUM, attacker_compound=MEDIUM, defender_compound=MEDIUM,
        tyre_age_at_pit=35, conditions=conditions, uncertainty=uncertainty,
        n_sims=3000, seed=4,
    )

    assert 0.0 <= fresh_defender.probability <= 1.0
    assert 0.0 <= worn_defender.probability <= 1.0
    # A defender staying out on a tyre well past its cliff loses more time,
    # so the undercut should succeed more often than against a fresh tyre.
    assert worn_defender.probability > fresh_defender.probability


def test_undercut_handles_a_one_lap_window():
    conditions = make_conditions()
    uncertainty = RaceUncertainty(lap_time_noise_std=0.2, pit_stop_std=1.0)

    result = undercut_probability(
        old_compound=MEDIUM, attacker_compound=SOFT, defender_compound=MEDIUM,
        tyre_age_at_pit=20, conditions=conditions, uncertainty=uncertainty,
        window_laps=1, n_sims=500, seed=5,
    )

    assert 0.0 <= result.probability <= 1.0
    assert result.attacker_total.shape == (500,)
