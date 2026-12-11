"""Data structures shared across the strategy engine and GUI."""

from dataclasses import dataclass
from enum import Enum


class Weather(Enum):
    DRY = "Dry"
    DAMP = "Damp"
    WET = "Wet"


@dataclass
class TyreCompound:
    """One tyre compound's performance characteristics.

    All figures are relative to `RaceConditions.base_lap_time`, which is the
    dry, fresh-tyre reference lap time.
    """
    name: str
    pace_delta: float          # s/lap vs. base_lap_time when fresh (negative = faster than reference)
    wear_rate: float           # s/lap of degradation added per lap of tyre age (linear slope)
    tyre_life: int             # laps before the performance "cliff" kicks in
    cliff_factor: float = 0.15  # severity of the post-cliff penalty (s/lap^2 beyond tyre_life)
    wet_suitable: bool = False  # True for intermediates/wets


@dataclass
class RaceConditions:
    race_distance: int                  # laps
    base_lap_time: float                # s, dry reference lap time on a fresh tyre
    pit_stop_loss: float                # s lost per pit stop (pit lane time delta)
    weather: Weather = Weather.DRY
    track_temp_multiplier: float = 1.0  # >1 = hotter track = faster degradation
    max_stops: int = 3
    enforce_compound_rule: bool = True  # must use >=2 different dry compounds (dry races only)


@dataclass
class Stint:
    compound: TyreCompound
    length: int       # laps
    start_lap: int    # 1-indexed lap the stint starts on


@dataclass
class StrategyResult:
    stints: list[Stint]
    total_time: float
    stops: int

    @property
    def compound_sequence(self) -> str:
        return " -> ".join(s.compound.name for s in self.stints)

    @property
    def stint_lengths(self) -> str:
        return " / ".join(str(s.length) for s in self.stints)
