"""Safety car and virtual safety car (VSC) periods for the Monte Carlo model.

A race is neutralised for some laps at random. During those laps every car
runs at a set fraction of normal pace, and a pit stop made under the
neutralisation costs less, because the field is already slow. A strategy whose
stop falls under one gains time, and the stop timing in a plan is therefore
exposed to luck.

The default rates and factors are rough, assumed values for a modern F1 race.
They are not fitted. Set them from the history of the track you care about.

Simplifications, all in `strategy.monte_carlo`:

- a neutralised lap is `base_lap_time * lap_time_factor`, with no tyre
  wear term and no lap noise
- neutralised laps still count towards tyre age
- the field is not bunched up, so the stop discount is the only advantage
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class NeutralisationEvent:
    """One kind of neutralisation, such as a full safety car or a VSC."""
    name: str
    probability_per_lap: float  # chance a new period starts on any lap that is not already neutralised
    duration_laps: int
    lap_time_factor: float      # lap time as a multiple of base_lap_time while it lasts
    pit_loss_factor: float      # pit stop loss as a multiple of the usual loss while it lasts


@dataclass
class SafetyCarModel:
    events: list[NeutralisationEvent] = field(default_factory=list)
    # A car pits under a neutralisation if its planned stop is at most this
    # many laps away. Teams bring a stop forward to take the discount.
    pit_lookahead_laps: int = 8

    @classmethod
    def default(cls) -> "SafetyCarModel":
        """Assumed rates: about 0.5 safety cars and 0.4 VSC periods in a 57 lap race."""
        return cls(events=[
            NeutralisationEvent("Safety car", probability_per_lap=0.009, duration_laps=4,
                                lap_time_factor=1.45, pit_loss_factor=0.55),
            NeutralisationEvent("VSC", probability_per_lap=0.007, duration_laps=2,
                                lap_time_factor=1.30, pit_loss_factor=0.70),
        ])


@dataclass
class Neutralisations:
    """Sampled neutralisation periods, one row per simulation and one column per lap."""
    active: np.ndarray       # bool, True on a neutralised lap
    lap_factor: np.ndarray   # multiple of base_lap_time on that lap, 1.0 when not neutralised
    pit_factor: np.ndarray   # multiple of the pit stop loss for a stop at the end of that lap


def sample_neutralisations(model: SafetyCarModel, n_sims: int, n_laps: int,
                           rng: np.random.Generator) -> Neutralisations:
    """Draw neutralisation periods for `n_sims` races of `n_laps` laps.

    Each event type is drawn independently. Where two overlap on a lap, the
    slower lap time and the cheaper pit stop apply.
    """
    active = np.zeros((n_sims, n_laps), dtype=bool)
    lap_factor = np.ones((n_sims, n_laps))
    pit_factor = np.ones((n_sims, n_laps))

    for event in model.events:
        event_active = np.zeros((n_sims, n_laps), dtype=bool)
        laps_left = np.zeros(n_sims, dtype=int)
        for lap in range(n_laps):
            starts = (laps_left == 0) & (rng.random(n_sims) < event.probability_per_lap)
            laps_left = np.where(starts, event.duration_laps, laps_left)
            event_active[:, lap] = laps_left > 0
            laps_left = np.maximum(laps_left - 1, 0)

        active |= event_active
        lap_factor = np.where(event_active, np.maximum(lap_factor, event.lap_time_factor), lap_factor)
        pit_factor = np.where(event_active, np.minimum(pit_factor, event.pit_loss_factor), pit_factor)

    return Neutralisations(active=active, lap_factor=lap_factor, pit_factor=pit_factor)
