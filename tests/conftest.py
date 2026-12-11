from pathlib import Path

import pytest

from calibration.fastf1_loader import clean_laps
from calibration.lap_csv import read_laps_csv

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bahrain_2023_race_laps.csv"


@pytest.fixture(scope="session")
def laps():
    """Raw laps for 5 drivers from the 2023 Bahrain GP."""
    return read_laps_csv(FIXTURE_PATH)


@pytest.fixture(scope="session")
def clean(laps):
    return clean_laps(laps)
