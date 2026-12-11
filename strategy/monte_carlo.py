"""Monte Carlo evaluation of a fixed strategy.

optimizer.py finds the fastest strategy under the deterministic model. This
module takes a strategy that is already chosen and asks how it behaves when
tyre wear, lap-to-lap pace, pit stop time and safety cars are random.

The approach follows the general idea in Heilmeier et al. (2020), "Application
of Monte Carlo Methods to Consider Probabilistic Effects in a Race Simulation
for Circuit Motorsport", Applied Sciences 10(12), 4229
(https://www.mdpi.com/2076-3417/10/12/4229): replace fixed parameters with
distributions and run the race many times. This is a much smaller model than
the paper's. It simulates cars in isolation, with no retirements, traffic or
overtaking.

Functions:

- simulate_strategy     distribution of total race time for one strategy
- compare_strategies    how often strategy A beats strategy B
- undercut_probability  how often an early stop puts a car ahead of a rival

Each lap is computed for all simulations at once with numpy, so the Python
loops run over laps, not over simulations.
"""

from dataclasses import dataclass

import numpy as np

from .degradation import mismatch_penalty, wear_multiplier
from .models import RaceConditions, StrategyResult, TyreCompound
from .neutralisation import Neutralisations, SafetyCarModel, sample_neutralisations
from .uncertainty import CompoundUncertainty, RaceUncertainty

MIN_LAP_TIME = 1.0  # s, stops a large negative noise draw giving a zero or negative lap


def _pit_losses(conditions: RaceConditions, uncertainty: RaceUncertainty,
                n_sims: int, rng: np.random.Generator) -> np.ndarray:
    """Time lost (s) to one pit stop in each simulation."""
    losses = rng.normal(conditions.pit_stop_loss, uncertainty.pit_stop_std, size=n_sims)
    return np.clip(losses, 0.0, None)


def _green_lap_time(base_lap_time, pace_delta, wear_rate, multiplier, age, cliff_factor, cliff_onset, penalty):
    """Lap time (s) before noise, with the same terms as `degradation.effective_lap_time`.

    Every argument may be a scalar or an array, so one call can cover all
    simulations, each on its own stint.
    """
    overage = age - cliff_onset
    cliff_penalty = np.where(overage > 0, cliff_factor * overage ** 2, 0.0)
    return base_lap_time + pace_delta + wear_rate * multiplier * age + cliff_penalty + penalty


def _lap_times(compound: TyreCompound, ages: np.ndarray, conditions: RaceConditions,
               uncertainty: RaceUncertainty, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    """Simulated lap times (s) for `compound` at each age in `ages`.

    Returns an array of shape (n_sims, len(ages)). Wear rate and cliff onset
    are drawn once per simulation because they describe one physical tyre.
    Lap-to-lap noise is drawn again for every lap.
    """
    comp_unc = uncertainty.compounds.get(compound.name, CompoundUncertainty())
    multiplier = wear_multiplier(conditions)
    penalty = mismatch_penalty(compound, conditions)

    cliff_onset = rng.normal(compound.tyre_life, comp_unc.cliff_onset_std, size=n_sims)
    wear_rate = np.clip(rng.normal(compound.wear_rate, comp_unc.wear_rate_std, size=n_sims), 0.0, None)

    times = np.empty((n_sims, len(ages)))
    for i, age in enumerate(ages):
        lap_time = _green_lap_time(conditions.base_lap_time, compound.pace_delta, wear_rate, multiplier,
                                   age, compound.cliff_factor, cliff_onset, penalty)
        noise = rng.normal(0.0, uncertainty.lap_time_noise_std, size=n_sims)
        times[:, i] = np.clip(lap_time + noise, MIN_LAP_TIME, None)

    return times


def simulate_strategy(strategy: StrategyResult, conditions: RaceConditions,
                      uncertainty: RaceUncertainty, n_sims: int = 5000,
                      seed: int | None = None, safety_car: SafetyCarModel | None = None,
                      neutralisations: Neutralisations | None = None) -> np.ndarray:
    """Simulate `strategy` `n_sims` times and return the total race time (s) of each run.

    The race is run lap by lap. Every stint plans a number of laps, and a
    car pits when it has run them. For a plan made from a mid-race state,
    the total is the time to finish from that state.

    With a `safety_car` model, neutralisation periods are sampled and a car
    pits early under one when its planned stop is within
    `safety_car.pit_lookahead_laps`. The final stint then runs the laps the
    earlier stint gave up. To give several strategies the same neutralisations,
    sample them once with `sample_neutralisations` and pass them as
    `neutralisations`.
    """
    rng = np.random.default_rng(seed)
    stints = strategy.stints
    n_stints = len(stints)
    n_laps = sum(s.length for s in stints)

    if neutralisations is None and safety_car is not None:
        neutralisations = sample_neutralisations(safety_car, n_sims, n_laps, rng)
    lookahead = safety_car.pit_lookahead_laps if safety_car is not None else 0

    # One wear rate and one cliff lap per simulation and stint, drawn up front.
    wear_rate = np.empty((n_sims, n_stints))
    cliff_onset = np.empty((n_sims, n_stints))
    for i, stint in enumerate(stints):
        comp_unc = uncertainty.compounds.get(stint.compound.name, CompoundUncertainty())
        cliff_onset[:, i] = rng.normal(stint.compound.tyre_life, comp_unc.cliff_onset_std, size=n_sims)
        wear_rate[:, i] = np.clip(rng.normal(stint.compound.wear_rate, comp_unc.wear_rate_std, size=n_sims), 0.0, None)

    pace_delta = np.array([s.compound.pace_delta for s in stints])
    cliff_factor = np.array([s.compound.cliff_factor for s in stints])
    penalty = np.array([mismatch_penalty(s.compound, conditions) for s in stints])
    plan_length = np.array([s.length for s in stints])
    start_age = np.array([s.start_age for s in stints])
    multiplier = wear_multiplier(conditions)

    rows = np.arange(n_sims)
    stint_index = np.zeros(n_sims, dtype=int)
    laps_in_stint = np.zeros(n_sims, dtype=int)
    total_time = np.zeros(n_sims)
    if strategy.pit_before_first_stint:
        total_time += _pit_losses(conditions, uncertainty, n_sims, rng)

    for lap in range(n_laps):
        age = start_age[stint_index] + laps_in_stint
        lap_time = _green_lap_time(
            conditions.base_lap_time, pace_delta[stint_index], wear_rate[rows, stint_index], multiplier, age,
            cliff_factor[stint_index], cliff_onset[rows, stint_index], penalty[stint_index],
        )
        noise = rng.normal(0.0, uncertainty.lap_time_noise_std, size=n_sims)
        lap_time = np.clip(lap_time + noise, MIN_LAP_TIME, None)
        if neutralisations is not None:
            lap_time = np.where(neutralisations.active[:, lap],
                                conditions.base_lap_time * neutralisations.lap_factor[:, lap], lap_time)
        total_time += lap_time
        laps_in_stint = laps_in_stint + 1

        if lap == n_laps - 1:
            break

        has_next_stint = stint_index < n_stints - 1
        laps_to_plan = plan_length[stint_index] - laps_in_stint
        pit = has_next_stint & (laps_to_plan <= 0)
        if neutralisations is not None:
            pit = pit | (has_next_stint & neutralisations.active[:, lap] & (laps_to_plan <= lookahead))

        if pit.any():
            loss = _pit_losses(conditions, uncertainty, n_sims, rng)
            if neutralisations is not None:
                loss = loss * neutralisations.pit_factor[:, lap]
            total_time += np.where(pit, loss, 0.0)
            stint_index = stint_index + pit
            laps_in_stint = np.where(pit, 0, laps_in_stint)

    return total_time


@dataclass
class StrategyComparison:
    times_a: np.ndarray
    times_b: np.ndarray
    win_probability_a: float  # fraction of simulations where A finishes ahead of B
    mean_a: float
    mean_b: float
    median_a: float
    median_b: float


def compare_strategies(strategy_a: StrategyResult, strategy_b: StrategyResult,
                       conditions: RaceConditions, uncertainty: RaceUncertainty,
                       n_sims: int = 5000, seed: int | None = None,
                       safety_car: SafetyCarModel | None = None) -> StrategyComparison:
    """Simulate both strategies and compare them.

    Tyre wear, lap noise and pit stop draws are independent between the two.
    Neutralisations are shared, because a safety car comes out for the whole
    field. Run i of A is compared with run i of B, so `win_probability_a` is
    the fraction of runs where A has the lower total time.
    """
    seed_b = None if seed is None else seed + 1
    neutralisations = None
    if safety_car is not None:
        n_laps = max(sum(s.length for s in strategy_a.stints), sum(s.length for s in strategy_b.stints))
        neutral_rng = np.random.default_rng(None if seed is None else seed + 2)
        neutralisations = sample_neutralisations(safety_car, n_sims, n_laps, neutral_rng)

    times_a = simulate_strategy(strategy_a, conditions, uncertainty, n_sims, seed, safety_car, neutralisations)
    times_b = simulate_strategy(strategy_b, conditions, uncertainty, n_sims, seed_b, safety_car, neutralisations)

    return StrategyComparison(
        times_a=times_a, times_b=times_b,
        win_probability_a=float(np.mean(times_a < times_b)),
        mean_a=float(np.mean(times_a)), mean_b=float(np.mean(times_b)),
        median_a=float(np.median(times_a)), median_b=float(np.median(times_b)),
    )


@dataclass
class UndercutResult:
    probability: float
    mean_net_gain: float  # mean time (s) the attacker gains over the window
    attacker_total: np.ndarray
    defender_total: np.ndarray


def undercut_probability(old_compound: TyreCompound, attacker_compound: TyreCompound,
                         defender_compound: TyreCompound, tyre_age_at_pit: int,
                         conditions: RaceConditions, uncertainty: RaceUncertainty,
                         gap_seconds: float = 0.0, window_laps: int = 3,
                         n_sims: int = 5000, seed: int | None = None) -> UndercutResult:
    """Probability that an undercut works.

    Over a window of `window_laps` laps:

    - the attacker pits first and runs every lap on fresh `attacker_compound`
    - the defender stays out for one more lap on `old_compound`, then pits
      and runs the other `window_laps - 1` laps on fresh `defender_compound`

    `tyre_age_at_pit` is the age of the defender's old tyre on that extra lap.
    `gap_seconds` is how far behind the defender the attacker is before the
    stops (0 means right behind). The undercut works in a simulation if the
    defender loses more time over the window than that gap.
    """
    rng = np.random.default_rng(seed)

    pit_loss_attacker = _pit_losses(conditions, uncertainty, n_sims, rng)
    pit_loss_defender = _pit_losses(conditions, uncertainty, n_sims, rng)

    attacker_laps = _lap_times(
        attacker_compound, np.arange(window_laps), conditions, uncertainty, n_sims, rng)
    defender_extra_lap = _lap_times(
        old_compound, np.array([tyre_age_at_pit]), conditions, uncertainty, n_sims, rng)[:, 0]
    defender_fresh_laps = _lap_times(
        defender_compound, np.arange(window_laps - 1), conditions, uncertainty, n_sims, rng)

    attacker_total = pit_loss_attacker + attacker_laps.sum(axis=1)
    defender_total = defender_extra_lap + pit_loss_defender + defender_fresh_laps.sum(axis=1)

    net_gain = defender_total - attacker_total
    return UndercutResult(
        probability=float(np.mean(net_gain > gap_seconds)),
        mean_net_gain=float(np.mean(net_gain)),
        attacker_total=attacker_total, defender_total=defender_total,
    )
