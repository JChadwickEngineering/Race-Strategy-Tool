import pandas as pd
import pytest

from calibration.lap_csv import read_laps_csv, write_laps_csv


def test_round_trip_keeps_times_missing_values_and_string_columns(tmp_path):
    laps = pd.DataFrame({
        "Driver": ["VER", "VER"],
        "LapNumber": [1.0, 2.0],
        "Compound": ["SOFT", "HARD"],
        "TrackStatus": ["12", "1"],  # must stay text, not become the number 12
        "IsAccurate": [False, True],
        "LapTime": pd.to_timedelta([99019, None], unit="ms"),
        "PitInTime": pd.to_timedelta([None, 1_234_567], unit="ms"),
        "PitOutTime": pd.to_timedelta([None, None], unit="ms"),
        "Deleted": [None, None],
    })
    path = tmp_path / "laps.csv"

    write_laps_csv(laps, path)
    back = read_laps_csv(path)

    assert back["TrackStatus"].tolist() == ["12", "1"]
    assert back["IsAccurate"].tolist() == [False, True]
    assert back["LapTime"].dt.total_seconds().iloc[0] == pytest.approx(99.019)
    assert pd.isna(back["LapTime"].iloc[1])
    assert back["PitInTime"].dt.total_seconds().iloc[1] == pytest.approx(1234.567)
    assert back["PitOutTime"].isna().all()
    assert back["Deleted"].ne(True).all()


def test_fixture_loads_with_the_columns_the_calibration_reads(laps):
    assert len(laps) == 268
    assert set(laps["Driver"]) == {"VER", "PER", "ALO", "HAM", "LEC"}
    assert laps["LapTime"].dtype.kind == "m"  # a timedelta, whatever resolution this pandas version picks
    assert laps["TrackStatus"].map(type).eq(str).all()
