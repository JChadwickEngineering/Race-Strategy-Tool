"""Read and write lap data as CSV, for the test fixture.

The fixture is plain text so it can be read in a diff and loaded without
unpickling. Lap and pit times are stored as whole milliseconds, which is the
resolution FastF1 gives, and come back as timedeltas.
"""

from pathlib import Path

import pandas as pd

TIME_COLUMNS = ["LapTime", "PitInTime", "PitOutTime"]
STRING_COLUMNS = {"Driver": str, "Compound": str, "TrackStatus": str}  # TrackStatus is digits such as "12"


def write_laps_csv(laps: pd.DataFrame, path: Path) -> None:
    """Write `laps` to `path`, with each time column as integer milliseconds."""
    out = laps.copy()
    for column in TIME_COLUMNS:
        out[column] = (out[column].dt.total_seconds() * 1000).round().astype("Int64")
    out.to_csv(path, index=False)


def read_laps_csv(path: Path) -> pd.DataFrame:
    """Read a file written by `write_laps_csv`, with the time columns as timedeltas."""
    laps = pd.read_csv(path, dtype=STRING_COLUMNS)
    for column in TIME_COLUMNS:
        laps[column] = pd.to_timedelta(laps[column], unit="ms")
    laps["IsAccurate"] = laps["IsAccurate"].astype(bool)
    return laps
