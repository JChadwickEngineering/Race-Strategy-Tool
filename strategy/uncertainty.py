"""Standard deviations that turn the deterministic model into a probabilistic one.

Each field is the spread around a mean already held in models.py. With every
std set to 0, `monte_carlo.simulate_strategy` returns the same total as the
deterministic model (checked in tests/test_monte_carlo.py).
"""

from dataclasses import dataclass, field


@dataclass
class CompoundUncertainty:
    """Spread in one compound's degradation.

    wear_rate_std   - spread in wear rate. One value is drawn per simulated
                       stint, so a tyre that wears fast keeps wearing fast
                       for its whole life.
    cliff_onset_std - spread in the lap where the cliff starts. Applied to
                       `tyre_life`, again once per simulated stint.
    """
    wear_rate_std: float = 0.0
    cliff_onset_std: float = 0.0


@dataclass
class RaceUncertainty:
    """Spread in the race-wide random effects.

    lap_time_noise_std - lap-to-lap noise from driver and track, drawn fresh
                          every simulated lap
    pit_stop_std        - spread in the time lost per pit stop
    compounds            - per-compound degradation spread, keyed by
                            TyreCompound.name. A compound with no entry has no
                            degradation spread but still gets the two noise
                            terms above.
    """
    lap_time_noise_std: float = 0.15
    pit_stop_std: float = 1.5
    compounds: dict[str, CompoundUncertainty] = field(default_factory=dict)
