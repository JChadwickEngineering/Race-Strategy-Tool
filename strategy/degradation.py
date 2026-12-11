"""Deterministic lap time model.

For a compound at a given tyre age:

    lap_time = base_lap_time + pace_delta
               + wear_rate * wear_multiplier * age
               + cliff penalty (quadratic, past tyre_life)
               + wrong-compound penalty (slicks in the wet, wets on a dry track)

strategy.monte_carlo repeats the same calculation with random draws.
"""

from .models import RaceConditions, TyreCompound, Weather

# Wear-rate multiplier by weather. These are assumed values, not fitted.
WEATHER_WEAR_MULTIPLIER = {
    Weather.DRY: 1.0,
    Weather.DAMP: 1.3,
    Weather.WET: 1.6,
}

# Flat lap time penalty (s) for running the wrong type of compound for the
# weather. One number stands in for both the lost pace and the risk.
UNSUITABLE_COMPOUND_PENALTY = 25.0


def wear_multiplier(conditions: RaceConditions) -> float:
    """Weather and track temperature scaling applied to a compound's wear_rate."""
    return WEATHER_WEAR_MULTIPLIER[conditions.weather] * conditions.track_temp_multiplier


def mismatch_penalty(compound: TyreCompound, conditions: RaceConditions) -> float:
    """UNSUITABLE_COMPOUND_PENALTY if the compound type does not match the weather, else 0."""
    wet_conditions = conditions.weather in (Weather.DAMP, Weather.WET)
    return UNSUITABLE_COMPOUND_PENALTY if wet_conditions != compound.wet_suitable else 0.0


def effective_lap_time(compound: TyreCompound, age: int, conditions: RaceConditions) -> float:
    """Expected lap time (s) for `compound` at `age` laps under `conditions`.

    age=0 is the first lap on a fresh tyre.
    """
    delta = compound.pace_delta + compound.wear_rate * wear_multiplier(conditions) * age

    overage = age - compound.tyre_life
    if overage > 0:
        delta += compound.cliff_factor * overage ** 2

    return conditions.base_lap_time + delta + mismatch_penalty(compound, conditions)


def stint_time(compound: TyreCompound, length: int, conditions: RaceConditions) -> float:
    """Total time (s) for `length` laps on a fresh tyre of `compound`."""
    return sum(effective_lap_time(compound, age, conditions) for age in range(length))
