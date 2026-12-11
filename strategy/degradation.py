"""Lap-time model: converts a tyre compound, its age, and the racing
conditions into a single expected lap time."""

from .models import TyreCompound, RaceConditions, Weather

# Multiplier applied to a compound's wear_rate based on weather. Damp/wet
# track surfaces accelerate graining and degradation relative to dry.
WEATHER_WEAR_MULTIPLIER = {
    Weather.DRY: 1.0,
    Weather.DAMP: 1.3,
    Weather.WET: 1.6,
}

# Lap time penalty (s) applied when a compound is mismatched to the
# conditions, e.g. slicks in the wet or wets on a dry track. Represents the
# combination of raw pace loss and the increased risk of running the wrong
# tyre in those conditions.
UNSUITABLE_COMPOUND_PENALTY = 25.0


def effective_lap_time(base_lap_time: float, compound: TyreCompound, age: int,
                        conditions: RaceConditions) -> float:
    """Expected lap time (s) for `compound` at `age` laps under `conditions`.

    age=0 is the first lap on a fresh tyre.
    """
    wear_multiplier = WEATHER_WEAR_MULTIPLIER[conditions.weather] * conditions.track_temp_multiplier
    delta = compound.pace_delta + compound.wear_rate * wear_multiplier * age

    overage = age - compound.tyre_life
    if overage > 0:
        delta += compound.cliff_factor * (overage ** 2)

    wet_conditions = conditions.weather in (Weather.DAMP, Weather.WET)
    if wet_conditions and not compound.wet_suitable:
        delta += UNSUITABLE_COMPOUND_PENALTY
    elif not wet_conditions and compound.wet_suitable:
        delta += UNSUITABLE_COMPOUND_PENALTY

    return base_lap_time + delta


def stint_time(base_lap_time: float, compound: TyreCompound, length: int,
                conditions: RaceConditions) -> float:
    """Total time (s) to complete `length` laps on a fresh tyre of `compound`."""
    return sum(
        effective_lap_time(base_lap_time, compound, age, conditions)
        for age in range(length)
    )
