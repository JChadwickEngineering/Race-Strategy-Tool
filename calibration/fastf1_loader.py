"""Fetch a session's laps from FastF1 and keep the clean ones.

FastF1 needs network access the first time a session is loaded. It caches
what it downloads under `.fastf1_cache/`, so loading the same session again
works offline.
"""

from pathlib import Path

import fastf1
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / ".fastf1_cache"


def load_session_laps(year: int, event: str, session_type: str = "R"):
    """Load a session and return (laps, session).

    `event` is anything `fastf1.get_session` accepts: a name such as
    "Bahrain" or "Silverstone", or a round number. FastF1 matches names
    loosely, so a typo can resolve to a different event.
    `session_type` is "R" (race), "S" (sprint), "Q", "FP1", "FP2" or "FP3".
    """
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))

    session = fastf1.get_session(year, event, session_type)
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    return session.laps, session


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Keep laps that show normal racing pace, and add a `LapTimeSeconds` column.

    A lap is dropped if it is an in-lap or out-lap, if the track status was
    anything but green for the whole lap (`TrackStatus` is "1" only when it
    was), if it was deleted, if FastF1 does not mark it accurate, or if the
    tyre compound, tyre age or lap time is missing.
    """
    df = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna()]
    df = df[df["TrackStatus"] == "1"]
    df = df[df["Deleted"].ne(True)]  # a missing value counts as not deleted
    df = df[df["IsAccurate"]]
    df = df[df["Compound"].notna() & (df["Compound"] != "UNKNOWN")]
    df = df[df["TyreLife"].notna() & df["LapTime"].notna()].copy()
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
    return df
