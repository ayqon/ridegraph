"""Real London trips from Santander Cycles, TfL's bike hire scheme.

TfL publishes every hire: when and at which docking station it started and
ended, and how long it took. Unlike taxi data, both ends are exact, so this
is a clean, public record of real London demand and real London journey
times. Two studies use it: how well hires per area can be forecast an hour
ahead, and how well a ride's duration can be predicted before it starts.

Sources (TfL Open Data, "Powered by TfL Open Data"):

* journeys: https://cycling.data.tfl.gov.uk/ (``usage-stats``), weekly CSV files
* docking stations: the TfL Unified API, ``https://api.tfl.gov.uk/BikePoint``
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import haversine_m

# Columns of the weekly journey files published since September 2022.
JOURNEY_COLUMNS = (
    "Start date",
    "Start station number",
    "End date",
    "End station number",
    "Total duration (ms)",
)


@dataclass(frozen=True)
class Stations:
    number: np.ndarray  # int64, the "station number" used in journey files
    name: list[str]
    lat: np.ndarray
    lon: np.ndarray

    def __len__(self) -> int:
        return len(self.number)

    def index(self) -> dict[int, int]:
        return {int(n): i for i, n in enumerate(self.number)}


def read_stations(path: str | Path) -> Stations:
    """Docking stations from a saved response of TfL's ``/BikePoint`` endpoint.

    Journey files identify stations by the number TfL calls ``TerminalName``,
    not by the BikePoint id, so that is the number kept.
    """
    numbers, names, lats, lons = [], [], [], []
    for point in json.loads(Path(path).read_text()):
        props = {p.get("key"): p.get("value") for p in point.get("additionalProperties", [])}
        terminal = str(props.get("TerminalName", "")).strip()
        if not terminal.isdigit():
            continue
        numbers.append(int(terminal))
        names.append(str(point.get("commonName", "")))
        lats.append(float(point["lat"]))
        lons.append(float(point["lon"]))
    return Stations(np.array(numbers, dtype=np.int64), names, np.array(lats), np.array(lons))


@dataclass(frozen=True)
class Rides:
    """Hires as plain arrays, one entry per ride. Times are London local time."""

    start_s: np.ndarray  # int64 seconds since 1970-01-01 00:00 of the local clock
    duration_s: np.ndarray  # float64
    start_station: np.ndarray  # int64 station numbers
    end_station: np.ndarray
    electric: np.ndarray | None = None  # bool: an e-bike rather than a classic bike

    def __len__(self) -> int:
        return len(self.start_s)

    def take(self, index: np.ndarray) -> Rides:
        return Rides(
            self.start_s[index],
            self.duration_s[index],
            self.start_station[index],
            self.end_station[index],
            None if self.electric is None else self.electric[index],
        )

    @property
    def hour(self) -> np.ndarray:
        return (self.start_s % 86_400) / 3600.0

    @property
    def weekend(self) -> np.ndarray:
        # 1970-01-01 was a Thursday, so day 2 after it was a Saturday.
        return ((self.start_s // 86_400 + 3) % 7) >= 5


def join_rides(parts: list[Rides]) -> Rides:
    return Rides(
        np.concatenate([p.start_s for p in parts]),
        np.concatenate([p.duration_s for p in parts]),
        np.concatenate([p.start_station for p in parts]),
        np.concatenate([p.end_station for p in parts]),
        None
        if any(p.electric is None for p in parts)
        else np.concatenate([p.electric for p in parts if p.electric is not None]),
    )


def read_journeys(path: str | Path) -> Rides:
    """One weekly journey file. Older files use a different layout and are refused."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in JOURNEY_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: not a journey file in the 2022 layout (no {missing[0]!r})")
        starts, durations, origins, destinations, electric = [], [], [], [], []
        for row in reader:
            try:
                origin = int(row["Start station number"])
                destination = int(row["End station number"])
                duration = float(row["Total duration (ms)"]) / 1000.0
            except ValueError:
                continue  # a few rows have no station or duration
            starts.append(row["Start date"].strip().replace(" ", "T"))
            durations.append(duration)
            origins.append(origin)
            destinations.append(destination)
            electric.append("EBIKE" in row.get("Bike model", "").upper())
    start = np.array(starts, dtype="datetime64[m]").astype("datetime64[s]").astype(np.int64)
    return Rides(
        start,
        np.array(durations, dtype=np.float64),
        np.array(origins, dtype=np.int64),
        np.array(destinations, dtype=np.int64),
        np.array(electric, dtype=bool),
    )


def crow_km(rides: Rides, stations: Stations) -> np.ndarray:
    """Straight-line distance of each ride between its two docking stations."""
    at = stations.index()
    a = np.array([at[int(s)] for s in rides.start_station])
    b = np.array([at[int(s)] for s in rides.end_station])
    return np.array(
        [
            haversine_m(stations.lat[i], stations.lon[i], stations.lat[j], stations.lon[j]) / 1000
            for i, j in zip(a, b, strict=True)
        ]
    )


def clean(
    rides: Rides,
    stations: Stations,
    *,
    min_s: float = 60.0,
    max_s: float = 2 * 3600.0,
    min_kmh: float = 3.0,
    max_kmh: float = 30.0,
) -> Rides:
    """Keep rides between two different known stations that look like a journey.

    Hires that return to the same dock, or whose straight-line speed is
    below walking pace, are mostly leisure rides with no fixed route; they
    stay in the demand counts but not in the trip-time study. Rides faster
    than any cyclist manages are recording errors.
    """
    known = np.isin(rides.start_station, stations.number) & np.isin(
        rides.end_station, stations.number
    )
    keep = known & (rides.start_station != rides.end_station)
    keep &= (rides.duration_s >= min_s) & (rides.duration_s <= max_s)
    rides = rides.take(np.flatnonzero(keep))
    kmh = crow_km(rides, stations) / (rides.duration_s / 3600.0)
    return rides.take(np.flatnonzero((kmh >= min_kmh) & (kmh <= max_kmh)))


# -- demand: hires per area, an hour ahead ------------------------------------------


@dataclass(frozen=True)
class DemandGrid:
    """Hourly hire counts per square of the city: ``counts[cell, hour]``."""

    counts: np.ndarray  # int32 (cells, hours)
    first_hour: int  # hours since 1970-01-01 00:00, local time, of column 0
    cell_of_station: dict[int, int]
    cell_m: float

    @property
    def hours(self) -> np.ndarray:
        return self.first_hour + np.arange(self.counts.shape[1])


def demand_grid(rides: Rides, stations: Stations, *, cell_m: float = 500.0) -> DemandGrid:
    """Count hires leaving each ``cell_m`` square in each hour.

    Every hire counts here, round trips and leisure rides included: they are
    all demand for a bike at that dock at that time.
    """
    lat0, lon0 = float(stations.lat.min()), float(stations.lon.min())
    dlat = cell_m / 111_320.0
    dlon = cell_m / (111_320.0 * np.cos(np.radians(float(stations.lat.mean()))))
    row = ((stations.lat - lat0) // dlat).astype(np.int64)
    col = ((stations.lon - lon0) // dlon).astype(np.int64)
    squares, cell = np.unique(row * 100_000 + col, return_inverse=True)
    cell_of_station = {int(n): int(c) for n, c in zip(stations.number, cell, strict=True)}
    known = np.isin(rides.start_station, stations.number)
    rides = rides.take(np.flatnonzero(known))
    hour = rides.start_s // 3600
    first = int(hour.min())
    counts = np.zeros((len(squares), int(hour.max()) - first + 1), dtype=np.int32)
    cells = np.array([cell_of_station[int(s)] for s in rides.start_station], dtype=np.int64)
    np.add.at(counts, (cells, hour - first), 1)
    return DemandGrid(counts, first, cell_of_station, cell_m)


DEMAND_FEATURES = (
    "hour of day",
    "day of week",
    "usual for this square at this hour of the week",
    "last hour",
    "same hour yesterday",
    "same hour last week",
    "last three hours",
)


def demand_rows(
    grid: DemandGrid, hours: np.ndarray, usual: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Features and targets for every square at each of ``hours`` (column indices).

    Everything a feature uses is known before the hour starts. ``usual`` is
    the mean count per square and hour of the week from the training weeks.
    """
    c = grid.counts.astype(np.float64)
    n_cells = c.shape[0]
    absolute = grid.first_hour + hours
    hour_of_day = absolute % 24
    day = (absolute // 24 + 3) % 7  # Monday is 0
    hour_of_week = day * 24 + hour_of_day
    blocks = []
    for h, hod, dow, how in zip(hours, hour_of_day, day, hour_of_week, strict=True):
        blocks.append(
            np.column_stack(
                [
                    np.full(n_cells, hod),
                    np.full(n_cells, dow),
                    usual[:, how],
                    c[:, h - 1],
                    c[:, h - 24],
                    c[:, h - 168],
                    c[:, h - 3 : h].sum(axis=1),
                ]
            )
        )
    X = np.concatenate(blocks)
    y = np.concatenate([c[:, h] for h in hours])
    return X, y


def usual_counts(grid: DemandGrid, hours: np.ndarray) -> np.ndarray:
    """Mean count per square for each of the 168 hours of the week, over ``hours``."""
    absolute = grid.first_hour + hours
    hour_of_week = ((absolute // 24 + 3) % 7) * 24 + absolute % 24
    total = np.zeros((grid.counts.shape[0], 168))
    seen = np.zeros(168)
    np.add.at(total.T, hour_of_week, grid.counts[:, hours].T)
    np.add.at(seen, hour_of_week, 1)
    return total / np.maximum(seen, 1)


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(np.mean(2 * (term - (y - mu))))


def demand_study(
    grid: DemandGrid, *, test_hours: int = 14 * 24, seed: int = 0
) -> dict[str, dict[str, float]]:
    """Forecast next-hour hires per square; train on the earlier weeks, test on the last.

    Compared with three forecasts that need no model: the usual count for
    that square and hour of the week, the same hour a week earlier, and the
    last hour repeated.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    total_hours = grid.counts.shape[1]
    if total_hours < test_hours + 168 * 2:
        raise ValueError("need at least two weeks of training data before the test period")
    train = np.arange(168, total_hours - test_hours)
    test = np.arange(total_hours - test_hours, total_hours)
    usual = usual_counts(grid, train)
    X_train, y_train = demand_rows(grid, train, usual)
    X_test, y_test = demand_rows(grid, test, usual)
    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    forecasts = {
        "Same hour last week": X_test[:, 5],
        "Last hour repeated": X_test[:, 3],
        "Usual for this square and hour of the week": X_test[:, 2],
        "Gradient-boosted trees (Poisson)": model.predict(X_test),
    }
    n_cells = grid.counts.shape[0]
    city_actual = y_test.reshape(len(test), n_cells).sum(axis=1)
    results = {}
    for name, mu in forecasts.items():
        city = mu.reshape(len(test), n_cells).sum(axis=1)
        results[name] = {
            "poisson_deviance": poisson_deviance(y_test, mu),
            "mae_per_square": float(np.mean(np.abs(mu - y_test))),
            "city_hour_mape_pct": float(
                np.mean(np.abs(city - city_actual) / np.maximum(city_actual, 1)) * 100
            ),
        }
    return results
