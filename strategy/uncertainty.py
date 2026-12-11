"""Uncertainty parameters layered on top of the deterministic strategy
engine (models.py / degradation.py).

Every field here is a standard deviation applied to the corresponding
deterministic mean value, following the same lap-by-lap structure as
`degradation.effective_lap_time` so the two engines stay in sync — set
every std to 0 and `monte_carlo.simulate_strategy` reproduces the
deterministic model exactly (see tests/test_monte_carlo.py).
"""

from dataclasses import dataclass, field


@dataclass
class CompoundUncertainty:
    """Std devs for one compound's degradation behaviour.

    wear_rate_std   - lap-to-lap variability in how fast the tyre falls off,
                       drawn once per simulated stint (a tyre that runs
                       hotter/greener degrades faster for its whole life)
    cliff_onset_std - variability in exactly which lap the cliff starts;
                       real tyres don't all fall off on the same lap, so
                       this jitters `tyre_life` per simulated stint
    """
    wear_rate_std: float = 0.0
    cliff_onset_std: float = 0.0


@dataclass
class RaceUncertainty:
    """Std devs for the race-wide random effects.

    lap_time_noise_std - per-lap driver/track variability, applied on top
                          of the degradation model on every simulated lap
    pit_stop_std        - variability in pit stop execution time
    compounds            - per-compound degradation uncertainty, keyed by
                            TyreCompound.name; a compound with no entry gets
                            zero degradation variability (still subject to
                            lap_time_noise_std and pit_stop_std)
    """
    lap_time_noise_std: float = 0.15
    pit_stop_std: float = 1.5
    compounds: dict[str, CompoundUncertainty] = field(default_factory=dict)
