"""Strategy optimizer.

Finds the minimum-time way to cover `RaceConditions.race_distance` laps by
choosing, for each stint, a tyre compound and a stint length.

This is a dynamic program over three axes:
    dp[lap][compound_mask][stops] = minimum cumulative race time

- `lap`            laps completed so far
- `compound_mask`  bitmask of which compounds have been used at least once
                    (tracked so the mandatory two-compound rule can be
                    enforced on dry races)
- `stops`          number of pit stops made so far (capped at max_stops)

Transitions try every (compound, stint length) combination from the current
state. State space and transitions are both small (a handful of compounds,
a handful of stops), so this runs in well under a second for realistic race
distances.
"""

from .models import RaceConditions, TyreCompound, Stint, StrategyResult, Weather
from .degradation import effective_lap_time

INF = float("inf")


def _max_stint_length(compound: TyreCompound, remaining_laps: int) -> int:
    # Cap search depth a bit beyond the cliff point — stints run drastically
    # past tyre_life are never optimal, so this bounds the search without
    # affecting the result.
    return min(remaining_laps, compound.tyre_life + 15)


def optimize_strategy(conditions: RaceConditions, compounds: list[TyreCompound],
                       top_n: int = 5) -> list[StrategyResult]:
    n_laps = conditions.race_distance
    n_compounds = len(compounds)
    n_masks = 1 << n_compounds
    max_stops = conditions.max_stops

    dp = [[[INF] * (max_stops + 1) for _ in range(n_masks)] for _ in range(n_laps + 1)]
    parent = [[[None] * (max_stops + 1) for _ in range(n_masks)] for _ in range(n_laps + 1)]
    dp[0][0][0] = 0.0

    for lap in range(n_laps):
        for mask in range(n_masks):
            for stops in range(max_stops + 1):
                current_time = dp[lap][mask][stops]
                if current_time == INF:
                    continue

                for ci, compound in enumerate(compounds):
                    new_stops = stops if lap == 0 else stops + 1
                    if new_stops > max_stops:
                        continue

                    new_mask = mask | (1 << ci)
                    max_len = _max_stint_length(compound, n_laps - lap)
                    pit_loss = conditions.pit_stop_loss if lap > 0 else 0.0

                    running = 0.0
                    for length in range(1, max_len + 1):
                        running += effective_lap_time(conditions.base_lap_time, compound, length - 1, conditions)
                        next_lap = lap + length
                        if next_lap > n_laps:
                            break

                        candidate = current_time + running + pit_loss
                        if candidate < dp[next_lap][new_mask][new_stops]:
                            dp[next_lap][new_mask][new_stops] = candidate
                            parent[next_lap][new_mask][new_stops] = (lap, mask, stops, ci, length)

    # Collect every valid way of finishing the race, filter by the mandatory
    # compound rule, then rank by total time.
    finishers = []
    for mask in range(n_masks):
        for stops in range(max_stops + 1):
            time = dp[n_laps][mask][stops]
            if time == INF:
                continue
            n_used = bin(mask).count("1")
            if conditions.enforce_compound_rule and conditions.weather == Weather.DRY and n_used < 2:
                continue
            finishers.append((time, mask, stops))

    finishers.sort(key=lambda x: x[0])

    strategies = []
    seen = set()
    for time, mask, stops in finishers:
        stints = _backtrack(parent, n_laps, mask, stops, compounds)
        key = tuple((s.compound.name, s.length) for s in stints)
        if key in seen:
            continue
        seen.add(key)
        strategies.append(StrategyResult(stints=stints, total_time=time, stops=len(stints) - 1))
        if len(strategies) >= top_n:
            break

    return strategies


def _backtrack(parent, lap: int, mask: int, stops: int, compounds: list[TyreCompound]) -> list[Stint]:
    stints = []
    while lap > 0:
        prev_lap, prev_mask, prev_stops, ci, length = parent[lap][mask][stops]
        stints.append(Stint(compound=compounds[ci], length=length, start_lap=prev_lap + 1))
        lap, mask, stops = prev_lap, prev_mask, prev_stops
    stints.reverse()
    return stints
