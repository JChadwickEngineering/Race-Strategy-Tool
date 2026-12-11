"""Rebuild tests/fixtures/bahrain_2023_race_laps.csv from FastF1.

Keeps the columns the calibration code reads, for five drivers. Needs network
access the first time. Run from the project root:

    python scripts/build_bahrain_fixture.py

The checked-in fixture may differ slightly if FastF1 has since corrected its
timing data. The data comes from the Formula 1 live timing feed, so check the
terms for your use before redistributing it.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calibration.fastf1_loader import load_session_laps  # noqa: E402
from calibration.lap_csv import write_laps_csv  # noqa: E402

YEAR, EVENT, SESSION_TYPE = 2023, "Bahrain", "R"
DRIVERS = ["VER", "PER", "ALO", "HAM", "LEC"]
COLUMNS = [
    "Driver", "LapNumber", "Stint", "LapTime", "Compound", "TyreLife",
    "TrackStatus", "IsAccurate", "PitInTime", "PitOutTime", "Deleted",
]
OUTPUT = ROOT / "tests" / "fixtures" / "bahrain_2023_race_laps.csv"


def main():
    laps, _session = load_session_laps(YEAR, EVENT, SESSION_TYPE)
    subset = laps[laps["Driver"].isin(DRIVERS)][COLUMNS].reset_index(drop=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_laps_csv(subset, OUTPUT)
    print(f"Wrote {len(subset)} laps for {len(DRIVERS)} drivers to {OUTPUT}")


if __name__ == "__main__":
    main()
