"""Thin wrapper around the FastF1 API: fetches and lightly cleans a race
session's lap data for calibration.fit to build a strategy model from.

FastF1 needs network access on the first fetch of a given session; results
are cached locally under .fastf1_cache/ so re-running calibration on the
same session doesn't re-hit the API.
"""

from pathlib import Path

import fastf1
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / ".fastf1_cache"


def _ensure_cache_enabled():
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))


def load_session_laps(year: int, event: str, session_type: str = "R"):
    """Fetch a session's lap data.

    `event` is anything FastF1.get_session accepts for the round (e.g.
    'Bahrain', 'Silverstone', or a round number).
    `session_type`: 'R' race, 'S' sprint, 'Q' qualifying, 'FP1'/'FP2'/'FP3'.

    Returns (laps, session) — `session` is kept around for total_laps and
    other session-level metadata the caller may want.
    """
    _ensure_cache_enabled()
    session = fastf1.get_session(year, event, session_type)
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    return session.laps, session


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Keep only laps that represent uninterrupted, representative racing
    pace: no pit in/out lap, green flag only (TrackStatus == '1' — any
    other value means the status changed during the lap, e.g. SC/VSC/red
    flag), not deleted, FastF1's own accuracy flag, and a known tyre
    compound with a recorded age.
    """
    df = laps.copy()
    df = df[df["PitInTime"].isna() & df["PitOutTime"].isna()]
    df = df[df["TrackStatus"] == "1"]
    df = df[df["Deleted"].ne(True)]  # keep rows where Deleted isn't exactly True (NaN counts as "not deleted")
    df = df[df["IsAccurate"]]
    df = df[df["Compound"].notna() & (df["Compound"] != "UNKNOWN")]
    df = df[df["TyreLife"].notna() & df["LapTime"].notna()]
    df = df.copy()
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
    return df
