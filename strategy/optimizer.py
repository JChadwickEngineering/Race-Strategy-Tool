"""Tyre strategy optimiser.

Finds the lowest total race time for `RaceConditions.race_distance` laps by
choosing a compound and a length for each stint. It is a dynamic program over:

    dp[lap][compound_mask][stops] = minimum cumulative race time

- lap            laps completed so far
- compound_mask  bitmask of the compounds used at least once, needed for the
                 two-compound rule on dry races
- stops          pit stops made so far, capped at `max_stops`

Each transition adds one stint: every compound, every length. With a handful
of compounds and stops this runs in well under a second for race distances up
to about 100 laps.
"""

from .degradation import effective_lap_time
from .models import RaceConditions, Stint, StrategyResult, TyreCompound, Weather

INF = float("inf")

# A stint can run at most this many laps past `tyre_life`. Beyond that the
# quadratic cliff penalty costs more than a pit stop for any realistic
# cliff_factor. It is a hard limit, so a cliff_factor near 0 would exclude
# stints the model could otherwise price.
MAX_LAPS_PAST_CLIFF = 15


def optimize_strategy(conditions: RaceConditions, compounds: list[TyreCompound],
                      top_n: int = 5) -> list[StrategyResult]:
    """Return up to `top_n` distinct strategies, fastest first.

    Returns an empty list if no strategy covers the race distance within
    `conditions.max_stops` (and, on a dry race with the compound rule on,
    uses at least two compounds).
    """
    n_laps = conditions.race_distance
    n_masks = 1 << len(compounds)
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

                # The first stint starts the race, so it is not a pit stop.
                new_stops = stops if lap == 0 else stops + 1
                if new_stops > max_stops:
                    continue
                pit_loss = conditions.pit_stop_loss if lap > 0 else 0.0

                for ci, compound in enumerate(compounds):
                    new_mask = mask | (1 << ci)
                    max_len = min(n_laps - lap, compound.tyre_life + MAX_LAPS_PAST_CLIFF)

                    stint_so_far = 0.0
                    for length in range(1, max_len + 1):
                        stint_so_far += effective_lap_time(compound, length - 1, conditions)
                        next_lap = lap + length
                        candidate = current_time + stint_so_far + pit_loss
                        if candidate < dp[next_lap][new_mask][new_stops]:
                            dp[next_lap][new_mask][new_stops] = candidate
                            parent[next_lap][new_mask][new_stops] = (lap, mask, stops, ci, length)

    # Every way of finishing the race, minus those that break the compound rule.
    rule_applies = conditions.enforce_compound_rule and conditions.weather == Weather.DRY
    finishers = []
    for mask in range(n_masks):
        if rule_applies and mask.bit_count() < 2:
            continue
        for stops in range(max_stops + 1):
            time = dp[n_laps][mask][stops]
            if time != INF:
                finishers.append((time, mask, stops))
    finishers.sort(key=lambda finisher: finisher[0])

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
    """Rebuild the stint list by following parent pointers back from the finish."""
    stints = []
    while lap > 0:
        prev_lap, prev_mask, prev_stops, ci, length = parent[lap][mask][stops]
        stints.append(Stint(compound=compounds[ci], length=length, start_lap=prev_lap + 1))
        lap, mask, stops = prev_lap, prev_mask, prev_stops
    stints.reverse()
    return stints
