"""Monte Carlo evaluation of the strategy engine.

Where optimizer.py finds the single best strategy under the deterministic
degradation model, this module takes a fixed strategy (a stint plan) and
asks: given real-world variability in tyre wear, driver pace and pit stop
execution, what does the *distribution* of race outcomes look like?

Three things are provided:

- simulate_strategy      distribution of total race time for one strategy
- compare_strategies     win probability of strategy A vs. strategy B
- undercut_probability   probability an early pit stop (the "undercut")
                          jumps a car ahead of a rival who stays out

All three are vectorised across simulations with numpy: each lap is
computed for every simulation at once, rather than looping run-by-run.
"""

from dataclasses import dataclass

import numpy as np

from .models import RaceConditions, StrategyResult, TyreCompound, Weather
from .degradation import WEATHER_WEAR_MULTIPLIER, UNSUITABLE_COMPOUND_PENALTY
from .uncertainty import RaceUncertainty, CompoundUncertainty


def _wear_multiplier(conditions: RaceConditions) -> float:
    return WEATHER_WEAR_MULTIPLIER[conditions.weather] * conditions.track_temp_multiplier


def _lap_times(compound: TyreCompound, ages: np.ndarray, comp_unc: CompoundUncertainty,
               conditions: RaceConditions, uncertainty: RaceUncertainty,
               n_sims: int, rng: np.random.Generator) -> np.ndarray:
    """Simulated lap times for `compound` at each age in `ages`.

    Returns an (n_sims, len(ages)) array. The wear rate and cliff onset are
    each drawn once per simulation (they describe one physical tyre), while
    lap_time_noise is drawn fresh for every lap.
    """
    wear_multiplier = _wear_multiplier(conditions)
    wet_conditions = conditions.weather in (Weather.DAMP, Weather.WET)

    cliff_onset = rng.normal(compound.tyre_life, comp_unc.cliff_onset_std, size=n_sims)
    wear_rate = np.clip(rng.normal(compound.wear_rate, comp_unc.wear_rate_std, size=n_sims), 0.0, None)

    times = np.empty((n_sims, len(ages)))
    for i, age in enumerate(ages):
        delta = compound.pace_delta + wear_rate * wear_multiplier * age

        overage = age - cliff_onset
        delta = delta + np.where(overage > 0, compound.cliff_factor * overage ** 2, 0.0)

        if wet_conditions and not compound.wet_suitable:
            delta = delta + UNSUITABLE_COMPOUND_PENALTY
        elif not wet_conditions and compound.wet_suitable:
            delta = delta + UNSUITABLE_COMPOUND_PENALTY

        noise = rng.normal(0.0, uncertainty.lap_time_noise_std, size=n_sims)
        times[:, i] = np.clip(conditions.base_lap_time + delta + noise, 1.0, None)

    return times


def simulate_strategy(strategy: StrategyResult, conditions: RaceConditions,
                       uncertainty: RaceUncertainty, n_sims: int = 5000,
                       seed: int | None = None) -> np.ndarray:
    """Run `n_sims` Monte Carlo simulations of `strategy` and return an
    array of total race times (s), one per simulation."""
    rng = np.random.default_rng(seed)
    total_time = np.zeros(n_sims)

    for stint_index, stint in enumerate(strategy.stints):
        comp_unc = uncertainty.compounds.get(stint.compound.name, CompoundUncertainty())
        ages = np.arange(stint.length)
        total_time += _lap_times(stint.compound, ages, comp_unc, conditions, uncertainty, n_sims, rng).sum(axis=1)

        if stint_index < len(strategy.stints) - 1:
            pit_loss = rng.normal(conditions.pit_stop_loss, uncertainty.pit_stop_std, size=n_sims)
            total_time += np.clip(pit_loss, 0.0, None)

    return total_time


@dataclass
class StrategyComparison:
    times_a: np.ndarray
    times_b: np.ndarray
    win_probability_a: float
    mean_a: float
    mean_b: float
    median_a: float
    median_b: float


def compare_strategies(strategy_a: StrategyResult, strategy_b: StrategyResult,
                        conditions: RaceConditions, uncertainty: RaceUncertainty,
                        n_sims: int = 5000, seed: int | None = None) -> StrategyComparison:
    """Run both strategies through independent Monte Carlo draws and report
    how often A beats B on total race time (win_probability_a)."""
    seed_b = None if seed is None else seed + 1
    times_a = simulate_strategy(strategy_a, conditions, uncertainty, n_sims, seed)
    times_b = simulate_strategy(strategy_b, conditions, uncertainty, n_sims, seed_b)

    return StrategyComparison(
        times_a=times_a, times_b=times_b,
        win_probability_a=float(np.mean(times_a < times_b)),
        mean_a=float(np.mean(times_a)), mean_b=float(np.mean(times_b)),
        median_a=float(np.median(times_a)), median_b=float(np.median(times_b)),
    )


@dataclass
class UndercutResult:
    probability: float
    mean_net_gain: float   # mean time (s) gained by the attacker over the window
    attacker_total: np.ndarray
    defender_total: np.ndarray


def undercut_probability(old_compound: TyreCompound, attacker_compound: TyreCompound,
                          defender_compound: TyreCompound, tyre_age_at_pit: int,
                          conditions: RaceConditions, uncertainty: RaceUncertainty,
                          gap_seconds: float = 0.0, window_laps: int = 3,
                          n_sims: int = 5000, seed: int | None = None) -> UndercutResult:
    """Probability that an undercut succeeds.

    The attacker pits now, fitting `attacker_compound` and pushing on fresh
    tyres for `window_laps` laps. The defender stays out one more lap on
    `old_compound` at `tyre_age_at_pit`, then pits into `defender_compound`
    and runs the remaining `window_laps - 1` laps.

    `gap_seconds` is the attacker's deficit to the defender on track before
    the attacker's stop (0 = running right behind). The undercut succeeds
    in a given simulation if the time the defender loses over the window
    exceeds that gap, i.e. the attacker emerges ahead.
    """
    rng = np.random.default_rng(seed)

    attacker_unc = uncertainty.compounds.get(attacker_compound.name, CompoundUncertainty())
    defender_out_unc = uncertainty.compounds.get(defender_compound.name, CompoundUncertainty())
    defender_old_unc = uncertainty.compounds.get(old_compound.name, CompoundUncertainty())

    pit_loss_attacker = np.clip(rng.normal(conditions.pit_stop_loss, uncertainty.pit_stop_std, size=n_sims), 0.0, None)
    pit_loss_defender = np.clip(rng.normal(conditions.pit_stop_loss, uncertainty.pit_stop_std, size=n_sims), 0.0, None)

    attacker_total = pit_loss_attacker + _lap_times(
        attacker_compound, np.arange(window_laps), attacker_unc, conditions, uncertainty, n_sims, rng,
    ).sum(axis=1)

    defender_stay_out = _lap_times(
        old_compound, np.array([tyre_age_at_pit]), defender_old_unc, conditions, uncertainty, n_sims, rng,
    )[:, 0]

    if window_laps > 1:
        defender_fresh = _lap_times(
            defender_compound, np.arange(window_laps - 1), defender_out_unc, conditions, uncertainty, n_sims, rng,
        ).sum(axis=1)
    else:
        defender_fresh = 0.0

    defender_total = defender_stay_out + pit_loss_defender + defender_fresh

    net_gain = defender_total - attacker_total
    probability = float(np.mean(net_gain > gap_seconds))

    return UndercutResult(
        probability=probability, mean_net_gain=float(np.mean(net_gain)),
        attacker_total=attacker_total, defender_total=defender_total,
    )
