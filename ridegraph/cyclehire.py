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

    def __len__(self) -> int:
        return len(self.start_s)

    def take(self, index: np.ndarray) -> Rides:
        return Rides(
            self.start_s[index],
            self.duration_s[index],
            self.start_station[index],
            self.end_station[index],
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
    )


def read_journeys(path: str | Path) -> Rides:
    """One weekly journey file. Older files use a different layout and are refused."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in JOURNEY_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: not a journey file in the 2022 layout (no {missing[0]!r})")
        starts, durations, origins, destinations = [], [], [], []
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
    start = np.array(starts, dtype="datetime64[m]").astype("datetime64[s]").astype(np.int64)
    return Rides(
        start,
        np.array(durations, dtype=np.float64),
        np.array(origins, dtype=np.int64),
        np.array(destinations, dtype=np.int64),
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
