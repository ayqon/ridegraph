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
    assert rides.electric is not None and rides.electric.tolist() == [False]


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


# -- demand ----------------------------------------------------------------------


def weekly_rides(weeks: int, seed: int = 0) -> tuple[Rides, Stations]:
    """Hires at two stations a kilometre apart with a strong daily rhythm."""
    rng = np.random.default_rng(seed)
    stations = Stations(np.array([1, 2]), ["A", "B"], np.array([51.50, 51.51]),
                        np.array([-0.10, -0.10]))  # fmt: skip
    start = np.datetime64("2025-03-03T00:00", "s").astype(np.int64)  # a Monday
    starts, origins = [], []
    for h in range(weeks * 168):
        hod = h % 24
        for station_no, peak in ((1, 8), (2, 18)):
            rate = 0.5 + 6 * np.exp(-0.5 * ((hod - peak) / 1.5) ** 2)
            for _ in range(rng.poisson(rate)):
                starts.append(start + h * 3600 + int(rng.integers(3600)))
                origins.append(station_no)
    n = len(starts)
    rides = Rides(np.array(starts), np.full(n, 600.0), np.array(origins),
                  np.where(np.array(origins) == 1, 2, 1))  # fmt: skip
    return rides, stations


def test_demand_grid_counts_every_hire_once():
    from ridegraph.cyclehire import demand_grid

    rides, stations = weekly_rides(1)
    grid = demand_grid(rides, stations)
    assert grid.counts.sum() == len(rides)
    assert grid.counts.shape[0] == 2  # two squares; the last quiet hour may be empty
    assert grid.cell_of_station[1] != grid.cell_of_station[2]


def test_demand_study_beats_repeating_the_last_hour():
    pytest.importorskip("sklearn")
    from ridegraph.cyclehire import demand_grid, demand_study

    rides, stations = weekly_rides(5)
    grid = demand_grid(rides, stations)
    by_hour: dict[str, list] = {}
    results = demand_study(grid, test_hours=168, city_by_hour=by_hour)
    assert len(by_hour["hours"]) == len(by_hour["Counted"]) == 168
    assert by_hour["Counted"] == grid.counts[:, -168:].sum(axis=0).tolist()
    model = results["Gradient-boosted trees (Poisson)"]["poisson_deviance"]
    assert model < results["Last hour repeated"]["poisson_deviance"]
    assert set(results) >= {"Usual for this square and hour of the week", "Same hour last week"}


def test_demand_study_needs_enough_weeks():
    from ridegraph.cyclehire import demand_grid, demand_study

    rides, stations = weekly_rides(2)
    with pytest.raises(ValueError, match="two weeks"):
        demand_study(demand_grid(rides, stations), test_hours=168)


# -- trip times --------------------------------------------------------------------


def test_trip_time_study_on_a_small_city():
    pytest.importorskip("sklearn")
    from ridegraph.cyclehire import trip_time_study
    from ridegraph.synthetic import grid_network

    network = grid_network(14, 14, seed=1)
    rng = np.random.default_rng(3)
    picks = rng.choice(network.num_nodes, 12, replace=False)
    stations = Stations(
        np.arange(1, 13), [f"S{i}" for i in range(12)], network.lat[picks], network.lon[picks]
    )
    n = 3000
    a = rng.integers(1, 13, n)
    b = (a + rng.integers(1, 12, n) - 1) % 12 + 1  # always a different station
    electric = rng.random(n) < 0.3
    start = np.datetime64("2025-03-03T06:00", "s").astype(np.int64) + np.sort(
        rng.integers(0, 21 * 86_400, n)
    )
    rides = Rides(start, np.zeros(n), a, b, electric)
    from ridegraph.cyclehire import crow_km

    km = crow_km(rides, stations) * 1.3
    speed = np.where(electric, 18.0, 13.0)  # km/h
    rides = Rides(start, km / speed * 3600 * rng.uniform(0.9, 1.1, n) + 30, a, b, electric)
    split = int(np.datetime64("2025-03-20T00:00", "s").astype(np.int64))
    result = trip_time_study(rides, stations, network, test_from_s=split)
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    learned = metrics["Gradient-boosted trees"]["mape_pct"]
    assert learned < metrics["Straight line at typical speed"]["mape_pct"]
    assert "Trees + history of the station pair" in metrics
    assert result["stations_on_map"] == 12


def test_the_study_command_writes_a_report(tmp_path):
    pytest.importorskip("sklearn")
    from ridegraph.__main__ import main
    from ridegraph.synthetic import grid_network

    network = grid_network(14, 14, seed=1)
    network.save(tmp_path / "net.npz")
    rng = np.random.default_rng(7)
    picks = rng.choice(network.num_nodes, 10, replace=False)
    points = [
        station(f"{100 + i:06d}", float(network.lat[p]), float(network.lon[p]), f"Dock {i}")
        for i, p in enumerate(picks)
    ]
    (tmp_path / "bikepoint.json").write_text(json.dumps(points))
    start = np.datetime64("2025-03-03T00:00", "m")
    files = []
    for week in range(5):
        lines = [HEADER]
        for k in range(900):
            t = start + np.timedelta64(week * 7 * 1440 + int(rng.integers(7 * 1440)), "m")
            a, b = rng.choice(10, 2, replace=False)
            minutes = int(rng.integers(5, 25))
            end = t + np.timedelta64(minutes, "m")
            lines.append(
                f"{k},{str(t).replace('T', ' ')},{100 + a:06d},Dock {a},"
                f"{str(end).replace('T', ' ')},{100 + b:06d},Dock {b},1,CLASSIC,"
                f"{minutes}m,{minutes * 60_000}"
            )
        path = tmp_path / f"{week}JourneyDataExtract.csv"
        path.write_text("\n".join(lines) + "\n")
        files.append(str(path))
    out = tmp_path / "cycle.json"
    code = main(
        ["cycle-study", "--network", str(tmp_path / "net.npz"),
         "--stations", str(tmp_path / "bikepoint.json"), "--journeys", *files,
         "--test-weeks", "1", "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    saved = json.loads(out.read_text())
    assert "Gradient-boosted trees (Poisson)" in saved["demand"]
    assert "## Ride times" in out.with_suffix(".md").read_text()


# -- weather and holidays ------------------------------------------------------------


def test_conditions_line_up_with_the_grid(tmp_path):
    from ridegraph.cyclehire import conditions, demand_grid

    rides, stations = weekly_rides(1)
    grid = demand_grid(rides, stations)
    first = np.datetime64(int(grid.first_hour), "h")
    times = [str(first + np.timedelta64(i, "h"))[:16] for i in range(3)]
    weather = {
        "hourly": {
            "time": times,
            "temperature_2m": [8.0, None, 10.0],  # a gap is filled from the hour before
            "precipitation": [0.0, 1.5, 0.0],
            "wind_speed_10m": [12.0, 14.0, 16.0],
        }
    }
    (tmp_path / "weather.json").write_text(json.dumps(weather))
    monday = str(first.astype("datetime64[D]"))
    holidays = {"england-and-wales": {"events": [{"title": "Test", "date": monday}]}}
    (tmp_path / "holidays.json").write_text(json.dumps(holidays))
    out = conditions(grid, tmp_path / "weather.json", tmp_path / "holidays.json")
    assert out[:3, 0].tolist() == [8.0, 8.0, 10.0]
    assert out[1, 1] == 1.5
    assert out[0, 3] == 1.0 and out[-1, 3] == 0.0


def test_weather_helps_when_rain_keeps_people_off_bikes():
    pytest.importorskip("sklearn")
    from ridegraph.cyclehire import demand_grid, demand_study

    rng = np.random.default_rng(4)
    stations = Stations(np.array([1, 2]), ["A", "B"], np.array([51.50, 51.51]),
                        np.array([-0.10, -0.10]))  # fmt: skip
    start = np.datetime64("2025-03-03T00:00", "s").astype(np.int64)
    hours = 5 * 168
    rain = (rng.random(hours) < 0.25).astype(float) * 3.0
    starts, origins = [], []
    for h in range(hours):
        hod = h % 24
        for station_no, peak in ((1, 8), (2, 18)):
            rate = (1 + 8 * np.exp(-0.5 * ((hod - peak) / 2) ** 2)) * (0.2 if rain[h] else 1.0)
            for _ in range(rng.poisson(rate)):
                starts.append(start + h * 3600 + int(rng.integers(3600)))
                origins.append(station_no)
    n = len(starts)
    rides = Rides(np.array(starts), np.full(n, 600.0), np.array(origins), np.full(n, 2))
    grid = demand_grid(rides, stations)
    # Line the conditions up with the grid's own hours, as conditions() does.
    rain_on_grid = rain[grid.hours - start // 3600]
    n_hours = len(rain_on_grid)
    extra = np.column_stack(
        [np.full(n_hours, 10.0), rain_on_grid, np.full(n_hours, 10.0), np.zeros(n_hours)]
    )
    results = demand_study(grid, test_hours=168, extra=extra)
    with_weather = results["Gradient-boosted trees + weather and holidays"]["poisson_deviance"]
    assert with_weather < results["Gradient-boosted trees (Poisson)"]["poisson_deviance"]


def test_pair_medians():
    from ridegraph.cyclehire import pair_medians

    pairs = np.array([7, 7, 7, 3, 3])
    values = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    med, n = pair_medians(pairs, values, np.array([3, 7, 9]))
    assert med[:2].tolist() == [3.0, 3.0] and np.isnan(med[2])
    assert n.tolist() == [2, 3, 0]


def test_pair_history_never_sees_the_ride_itself():
    from ridegraph.cyclehire import pair_history_features

    rng = np.random.default_rng(0)
    pairs = np.repeat(np.arange(20), 30)
    log_d = rng.normal(6, 0.3, len(pairs))
    log_d[5] = 50.0  # one absurd ride in pair 0
    train = np.ones(len(pairs), dtype=bool)
    train[-30:] = False  # pair 19 only in the test set
    out = pair_history_features(pairs, log_d, train)
    assert out[5, 1] < 30  # its own fold is left out of the count
    assert np.all(np.isnan(out[-30:, 0])) and np.all(out[-30:, 1] == 0)
    assert np.all(np.abs(out[:30, 0] - 6) < 0.5)  # the median shrugs off the outlier
