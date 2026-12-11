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
class RaceState:
    """Where a race stands when the optimiser is asked for a decision.

    Passed to `optimize_strategy` to plan the rest of a race that is already
    under way. All counts are as of the end of lap `laps_completed`, with the
    car about to start the next lap.
    """
    laps_completed: int
    current_compound: str                # TyreCompound.name of the tyre on the car
    tyre_age: int                        # laps already run on that tyre
    stops_made: int = 0
    compounds_used: tuple[str, ...] = () # earlier compounds, for the two-compound rule


@dataclass
class Stint:
    compound: TyreCompound
    length: int          # laps
    start_lap: int       # 1-indexed lap the stint starts on
    start_age: int = 0   # tyre age at the start. Above 0 only for the tyre already on the car in a mid-race plan.


@dataclass
class StrategyResult:
    """A stint plan and its predicted time.

    For a plan made at the start of a race, `total_time` is the whole race.
    For a plan made from a `RaceState`, it is the time to finish from there,
    and `stops` counts only the stops still to come.
    """
    stints: list[Stint]
    total_time: float
    stops: int
    pit_before_first_stint: bool = False  # True when a mid-race plan pits straight away

    @property
    def compound_sequence(self) -> str:
        names = " -> ".join(s.compound.name for s in self.stints)
        return f"Pit now -> {names}" if self.pit_before_first_stint else names

    @property
    def stint_lengths(self) -> str:
        return " / ".join(str(s.length) for s in self.stints)
