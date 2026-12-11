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

The search can also start part-way through a race. Pass a `RaceState` and it
plans the remaining laps from there. The first decision is then how many more
laps to run on the current tyre, which may be zero (pit now).
"""

from .degradation import effective_lap_time
from .models import RaceConditions, RaceState, Stint, StrategyResult, TyreCompound, Weather

INF = float("inf")

# A stint can run at most this many laps past `tyre_life`. Beyond that the
# quadratic cliff penalty costs more than a pit stop for the default cliff
# factors. It is a hard limit, so a cliff_factor near 0 would exclude stints
# the model could otherwise price.
MAX_LAPS_PAST_CLIFF = 15


def optimize_strategy(conditions: RaceConditions, compounds: list[TyreCompound],
                      top_n: int = 5, state: RaceState | None = None) -> list[StrategyResult]:
    """Return up to `top_n` distinct strategies, fastest first.

    With no `state` the plan covers the whole race from the grid. With a
    `state`, it covers the laps after `state.laps_completed`, `total_time` is
    the time to finish from that point, and the first stint continues the
    tyre already on the car.

    Returns an empty list if no strategy covers the distance within
    `conditions.max_stops` (and, on a dry race with the compound rule on,
    uses at least two compounds).

    Raises ValueError if `state` is inconsistent with the race or the
    compound list.
    """
    n_laps = conditions.race_distance
    n_masks = 1 << len(compounds)
    max_stops = conditions.max_stops
    index_of = {c.name: i for i, c in enumerate(compounds)}

    start_lap, start_mask, start_stops = 0, 0, 0
    if state is not None:
        start_lap, start_mask, start_stops = _validate_state(state, conditions, index_of)

    dp = [[[INF] * (max_stops + 1) for _ in range(n_masks)] for _ in range(n_laps + 1)]
    # parent entry: (previous lap, previous mask, previous stops, compound index, stint length, start age, continuing)
    parent = [[[None] * (max_stops + 1) for _ in range(n_masks)] for _ in range(n_laps + 1)]
    dp[start_lap][start_mask][start_stops] = 0.0

    if state is not None:
        _seed_current_stint(dp, parent, state, compounds[index_of[state.current_compound]],
                            index_of[state.current_compound], conditions, start_mask, start_stops)

    for lap in range(start_lap, n_laps):
        for mask in range(n_masks):
            for stops in range(max_stops + 1):
                current_time = dp[lap][mask][stops]
                if current_time == INF:
                    continue

                # The first stint of a race from the grid is not a pit stop.
                is_grid_start = state is None and lap == 0
                new_stops = stops if is_grid_start else stops + 1
                if new_stops > max_stops:
                    continue
                pit_loss = 0.0 if is_grid_start else conditions.pit_stop_loss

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
                            parent[next_lap][new_mask][new_stops] = (lap, mask, stops, ci, length, 0, False)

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
        stints, pits_straight_away = _backtrack(parent, n_laps, mask, stops, compounds, state)
        key = (pits_straight_away, tuple((s.compound.name, s.length) for s in stints))
        if key in seen:
            continue
        seen.add(key)
        strategies.append(StrategyResult(
            stints=stints, total_time=time, stops=stops - start_stops,
            pit_before_first_stint=pits_straight_away,
        ))
        if len(strategies) >= top_n:
            break

    return strategies


def _validate_state(state: RaceState, conditions: RaceConditions, index_of: dict[str, int]) -> tuple[int, int, int]:
    """Check a `RaceState` and return (start lap, compound mask used so far, stops made)."""
    if not 0 <= state.laps_completed < conditions.race_distance:
        raise ValueError(
            f"laps_completed must be from 0 to {conditions.race_distance - 1}, got {state.laps_completed}")
    if state.tyre_age < 0 or state.tyre_age > state.laps_completed:
        raise ValueError(f"tyre_age must be from 0 to laps_completed, got {state.tyre_age}")
    if not 0 <= state.stops_made <= conditions.max_stops:
        raise ValueError(f"stops_made must be from 0 to max_stops ({conditions.max_stops}), got {state.stops_made}")

    mask = 0
    for name in (*state.compounds_used, state.current_compound):
        if name not in index_of:
            raise ValueError(f"compound '{name}' is not in the compound list")
        mask |= 1 << index_of[name]
    return state.laps_completed, mask, state.stops_made


def _seed_current_stint(dp, parent, state: RaceState, compound: TyreCompound, ci: int,
                        conditions: RaceConditions, mask: int, stops: int) -> None:
    """Add the option of running more laps on the tyre already on the car.

    Each option costs no pit stop. Running zero more laps (pit now) needs no
    entry here, because it is the normal transition out of the start state.
    """
    lap = state.laps_completed
    max_extra = min(conditions.race_distance - lap,
                    compound.tyre_life + MAX_LAPS_PAST_CLIFF - state.tyre_age)
    elapsed = 0.0
    for extra in range(1, max_extra + 1):
        elapsed += effective_lap_time(compound, state.tyre_age + extra - 1, conditions)
        dp[lap + extra][mask][stops] = elapsed
        parent[lap + extra][mask][stops] = (lap, mask, stops, ci, extra, state.tyre_age, True)


def _backtrack(parent, lap: int, mask: int, stops: int, compounds: list[TyreCompound],
               state: RaceState | None) -> tuple[list[Stint], bool]:
    """Rebuild the stint list by following parent pointers back from the finish.

    Returns the stints and whether the plan pits straight away. That is only
    possible for a plan made from a `RaceState`, when its first stint is a
    fresh tyre and not a continuation of the one on the car.
    """
    stints = []
    first_is_continuing = False
    while parent[lap][mask][stops] is not None:
        prev_lap, prev_mask, prev_stops, ci, length, start_age, continuing = parent[lap][mask][stops]
        stints.append(Stint(compound=compounds[ci], length=length, start_lap=prev_lap + 1, start_age=start_age))
        first_is_continuing = continuing
        lap, mask, stops = prev_lap, prev_mask, prev_stops
    stints.reverse()
    return stints, state is not None and not first_is_continuing
