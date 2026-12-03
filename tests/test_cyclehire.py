"""Santander Cycles data: stations, journeys and cleaning."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ridegraph.cyclehire import Rides, Stations, clean, read_journeys, read_stations

HEADER = (
    "Number,Start date,Start station number,Start station,End date,End station number,"
    "End station,Bike number,Bike model,Total duration,Total duration (ms)"
)


def station(terminal: str, lat: float, lon: float, name: str = "Somewhere") -> dict:
    return {
        "id": f"BikePoints_{terminal}",
        "commonName": name,
        "lat": lat,
        "lon": lon,
        "additionalProperties": [{"key": "TerminalName", "value": terminal}],
    }


def test_stations_are_keyed_by_terminal_number(tmp_path):
    path = tmp_path / "bikepoint.json"
    path.write_text(
        json.dumps([station("001023", 51.51, -0.12, "Drury Lane"), station("", 51.5, -0.1)])
    )
    stations = read_stations(path)
    assert stations.number.tolist() == [1023]
    assert stations.name == ["Drury Lane"]


def test_reading_a_weekly_journey_file(tmp_path):
    path = tmp_path / "week.csv"
    path.write_text(
        HEADER
        + "\n1,2025-03-04 08:15,001023,Drury Lane,2025-03-04 08:30,200076,Somewhere,"
        + "1,CLASSIC,15m,900000"
        + "\n2,2025-03-04 08:20,,No station,2025-03-04 08:30,200076,Somewhere,"
        + "1,CLASSIC,10m,600000\n"
    )
    rides = read_journeys(path)
    assert len(rides) == 1
    assert rides.start_station.tolist() == [1023] and rides.end_station.tolist() == [200076]
    assert rides.duration_s.tolist() == [900.0]
    assert rides.hour.tolist() == [8.25]


def test_older_layouts_are_refused(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("Rental Id,Duration,Bike Id,End Date\n1,600,2,04/03/2019 08:30\n")
    with pytest.raises(ValueError, match="2022 layout"):
        read_journeys(path)


def test_cleaning_keeps_rides_that_look_like_journeys():
    stations = Stations(
        np.array([1, 2, 3]), ["A", "B", "C"], np.array([51.50, 51.51, 51.50]),
        np.array([-0.10, -0.10, -0.10]),
    )  # fmt: skip
    start = np.datetime64("2025-03-04T08:00", "s").astype(np.int64)
    rides = Rides(
        np.full(6, start),
        np.array([300.0, 300.0, 30.0, 300.0, 7200.0, 300.0]),
        np.array([1, 1, 1, 1, 1, 9]),
        np.array([2, 1, 2, 3, 2, 2]),
    )
    # 1.1 km in 5 min is fine; same dock, too short, 0 km apart (station 3 sits
    # on station 1), walking pace and an unknown station are not.
    assert clean(rides, stations).end_station.tolist() == [2]
