import numpy as np

from strategy.degradation import stint_time
from strategy.models import RaceConditions, RaceState, Stint, StrategyResult, TyreCompound
from strategy.monte_carlo import compare_strategies, simulate_strategy, undercut_probability
from strategy.neutralisation import NeutralisationEvent, SafetyCarModel, sample_neutralisations
from strategy.optimizer import optimize_strategy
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


NO_UNCERTAINTY = RaceUncertainty(lap_time_noise_std=0.0, pit_stop_std=0.0)


def test_zero_uncertainty_matches_the_optimiser_for_a_mid_race_plan():
    conditions = make_conditions(race_distance=58, max_stops=3)
    compounds = [SOFT, MEDIUM, HARD]
    states = [
        RaceState(laps_completed=20, current_compound="Hard", tyre_age=5, compounds_used=("Soft",)),  # continues
        RaceState(laps_completed=33, current_compound="Soft", tyre_age=33, compounds_used=("Hard",)),  # pits at once
    ]

    for state in states:
        best = optimize_strategy(conditions, compounds, top_n=1, state=state)[0]
        times = simulate_strategy(best, conditions, NO_UNCERTAINTY, n_sims=20, seed=1)
        assert np.allclose(times, best.total_time, atol=1e-6)


def test_sampled_neutralisations_respect_probability_and_duration():
    rng = np.random.default_rng(0)
    never = SafetyCarModel([NeutralisationEvent("SC", 0.0, 4, 1.4, 0.5)])
    always = SafetyCarModel([NeutralisationEvent("SC", 1.0, 4, 1.4, 0.5)])

    assert not sample_neutralisations(never, 10, 30, rng).active.any()

    sampled = sample_neutralisations(always, 10, 30, rng)
    assert sampled.active.all()
    assert np.all(sampled.lap_factor == 1.4)
    assert np.all(sampled.pit_factor == 0.5)


def test_a_neutralisation_lasts_for_its_duration():
    # Chance 1 starts a period on lap 0. It lasts 3 laps, then a new one starts.
    model = SafetyCarModel([NeutralisationEvent("SC", 1.0, 3, 1.4, 0.5)])
    sampled = sample_neutralisations(model, 1, 9, np.random.default_rng(0))
    assert sampled.active.all()

    # With a small chance, periods are separated by green laps.
    sparse = SafetyCarModel([NeutralisationEvent("SC", 0.05, 3, 1.4, 0.5)])
    laps = sample_neutralisations(sparse, 2000, 60, np.random.default_rng(1)).active
    assert 0.05 < laps.mean() < 0.4


def test_neutralisation_discounts_pit_stops_and_pits_early():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)], total_time=0, stops=1)
    # Neutralised on every lap: laps run at base_lap_time and the stop costs half.
    always = SafetyCarModel([NeutralisationEvent("SC", 1.0, 1000, 1.0, 0.5)])

    times = simulate_strategy(strategy, conditions, NO_UNCERTAINTY, n_sims=10, seed=1, safety_car=always)

    assert np.allclose(times, 40 * conditions.base_lap_time + 0.5 * conditions.pit_stop_loss)


def test_no_neutralisation_leaves_zero_uncertainty_result_unchanged():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)], total_time=0, stops=1)
    never = SafetyCarModel([NeutralisationEvent("SC", 0.0, 4, 1.4, 0.5)])

    without = simulate_strategy(strategy, conditions, NO_UNCERTAINTY, n_sims=10, seed=1)
    with_model = simulate_strategy(strategy, conditions, NO_UNCERTAINTY, n_sims=10, seed=1, safety_car=never)

    assert np.allclose(without, with_model)


def test_compared_strategies_share_the_same_neutralisations():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)], total_time=0, stops=1)

    comparison = compare_strategies(strategy, strategy, conditions, NO_UNCERTAINTY, n_sims=300, seed=3,
                                    safety_car=SafetyCarModel.default())

    # With no noise, the same strategy under the same neutralisations gives the same time.
    assert np.array_equal(comparison.times_a, comparison.times_b)
    assert comparison.times_a.std() > 0  # and the neutralisations did change the times


def test_default_neutralisations_widen_the_spread_of_race_times():
    conditions = make_conditions()
    strategy = StrategyResult(stints=[Stint(MEDIUM, 20, 1), Stint(HARD, 20, 21)], total_time=0, stops=1)
    uncertainty = RaceUncertainty(lap_time_noise_std=0.2, pit_stop_std=1.0)

    plain = simulate_strategy(strategy, conditions, uncertainty, n_sims=3000, seed=5)
    with_sc = simulate_strategy(strategy, conditions, uncertainty, n_sims=3000, seed=5,
                                safety_car=SafetyCarModel.default())

    assert np.std(with_sc) > np.std(plain)
