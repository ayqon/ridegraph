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

from .graph import RoadNetwork, haversine_m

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
    grid: DemandGrid, hours: np.ndarray, usual: np.ndarray, extra: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Features and targets for every square at each of ``hours`` (column indices).

    Everything a feature uses is known before the hour starts. ``usual`` is
    the mean count per square and hour of the week from the training weeks.
    ``extra`` adds city-wide columns per hour (weather, holidays), indexed
    like the grid's hours.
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
                    *([] if extra is None else [np.full(n_cells, v) for v in extra[h]]),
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
    grid: DemandGrid,
    *,
    test_hours: int = 14 * 24,
    seed: int = 0,
    extra: np.ndarray | None = None,
    city_by_hour: dict[str, list] | None = None,
) -> dict[str, dict[str, float]]:
    """Forecast next-hour hires per square; train on the earlier weeks, test on the last.

    Compared with three forecasts that need no model: the usual count for
    that square and hour of the week, the same hour a week earlier, and the
    last hour repeated. With ``extra`` (see ``conditions``), a second model
    also sees the weather and bank holidays. If ``city_by_hour`` is given,
    it is filled with city-wide hires per test hour, counted and forecast,
    for charts.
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

    def fitted(X: np.ndarray) -> HistGradientBoostingRegressor:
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
        return model.fit(X, y_train)

    forecasts = {
        "Same hour last week": X_test[:, 5],
        "Last hour repeated": X_test[:, 3],
        "Usual for this square and hour of the week": X_test[:, 2],
        "Gradient-boosted trees (Poisson)": fitted(X_train).predict(X_test),
    }
    if extra is not None:
        X_train_w, _ = demand_rows(grid, train, usual, extra)
        X_test_w, _ = demand_rows(grid, test, usual, extra)
        forecasts["Gradient-boosted trees + weather and holidays"] = fitted(X_train_w).predict(
            X_test_w
        )
    n_cells = grid.counts.shape[0]
    city_actual = y_test.reshape(len(test), n_cells).sum(axis=1)  # rows run hour by hour
    if city_by_hour is not None:
        first = np.datetime64(int(grid.first_hour), "h")
        city_by_hour["hours"] = [str(first + int(h)) for h in test]
        city_by_hour["Counted"] = city_actual.round().tolist()
        for name, mu in forecasts.items():
            city_by_hour[name] = mu.reshape(len(test), n_cells).sum(axis=1).round(1).tolist()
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


def conditions(
    grid: DemandGrid, weather_path: str | Path | None, holidays_path: str | Path | None
) -> np.ndarray:
    """City-wide conditions for each hour of the grid, one row per hour.

    Columns: temperature (C), rain (mm), wind (km/h) from an Open-Meteo
    hourly archive response, and whether the day is a bank holiday in England
    and Wales (GOV.UK's ``bank-holidays.json``). Missing weather hours (the
    clock change, gaps) take the previous hour's values.

    The weather is what was observed in that hour. A live system would use the
    forecast for the coming hour instead, which an hour ahead is close to it.
    """
    hours = grid.hours
    out = np.full((len(hours), 4), np.nan)
    if weather_path is not None:
        data = json.loads(Path(weather_path).read_text())["hourly"]
        at = {int(h): i for i, h in enumerate(hours)}
        stamps = np.array(data["time"], dtype="datetime64[h]").astype(np.int64)
        for k, name in enumerate(("temperature_2m", "precipitation", "wind_speed_10m")):
            for stamp, value in zip(stamps.tolist(), data[name], strict=True):
                if stamp in at and value is not None:
                    out[at[stamp], k] = value
        for k in range(3):
            column = out[:, k]
            for i in range(1, len(column)):
                if np.isnan(column[i]):
                    column[i] = column[i - 1]
    out[:, 3] = 0.0
    if holidays_path is not None:
        events = json.loads(Path(holidays_path).read_text())["england-and-wales"]["events"]
        days = {int(np.datetime64(e["date"], "D").astype(np.int64)) for e in events}
        out[:, 3] = np.isin(hours // 24, list(days)).astype(float)
    return out


# -- trip times: how long a ride will take ------------------------------------------

SNAP_M = 150.0  # a docking station further than this from any junction is off the map


def station_nodes(network: RoadNetwork, stations: Stations) -> dict[int, int]:
    """The junction nearest each docking station that lies on the map."""
    from .graph import OffNetworkError, snap

    nodes = {}
    for number, lat, lon in zip(stations.number, stations.lat, stations.lon, strict=True):
        try:
            nodes[int(number)] = snap(network, float(lat), float(lon), max_m=SNAP_M)
        except OffNetworkError:
            continue
    return nodes


def route_km(network: RoadNetwork, nodes: dict[int, int], pairs: set[tuple[int, int]]) -> dict:
    """Shortest street distance between docking stations, in kilometres.

    Streets are treated as two-way: in central London many one-way streets let
    cyclists ride against the flow, and the rest are a small detour. The
    distance is a feature, not a route a rider is told to follow.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = network.num_nodes
    graph = coo_matrix(
        (network.length_m.astype(np.float64), (network.src, network.dst)), shape=(n, n)
    ).tocsr()
    destinations: dict[int, set[int]] = {}
    for a, b in pairs:
        destinations.setdefault(a, set()).add(b)
    origins = sorted(destinations)
    found: dict[tuple[int, int], float] = {}
    for start in range(0, len(origins), 64):
        batch = origins[start : start + 64]
        dist = dijkstra(graph, directed=False, indices=[nodes[a] for a in batch])
        for row, a in enumerate(batch):
            for b in destinations[a]:
                d = dist[row, nodes[b]]
                if np.isfinite(d):
                    found[(a, b)] = d / 1000.0
    return found


TRIP_FEATURES = (
    "street km",
    "straight-line km",
    "hour of day",
    "day of week",
    "e-bike",
    "start latitude",
    "start longitude",
    "end latitude",
    "end longitude",
)


def pair_medians(
    pairs: np.ndarray, values: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Median of ``values`` and how many there were, per pair id, looked up for ``query``.

    Pairs in ``query`` with no values get NaN and a count of 0.
    """
    order = np.lexsort((values, pairs))
    p, v = pairs[order], values[order]
    ids, starts, counts = np.unique(p, return_index=True, return_counts=True)
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    medians = (v[lo] + v[hi]) / 2
    at = np.searchsorted(ids, query)
    at = np.minimum(at, len(ids) - 1)
    found = ids[at] == query
    return np.where(found, medians[at], np.nan), np.where(found, counts[at], 0)


def pair_history_features(
    pairs: np.ndarray, log_duration: np.ndarray, train: np.ndarray, *, folds: int = 5, seed: int = 0
) -> np.ndarray:
    """Median log duration and ride count for each ride's station pair, without leaks.

    A training ride sees only the rides in the other folds, so it never sees
    its own duration; a test ride sees every training ride.
    """
    out = np.full((len(pairs), 2), np.nan)
    tr = np.flatnonzero(train)
    fold = np.random.default_rng(seed).integers(0, folds, len(tr))
    for k in range(folds):
        own, rest = tr[fold == k], tr[fold != k]
        med, n = pair_medians(pairs[rest], log_duration[rest], pairs[own])
        out[own, 0], out[own, 1] = med, n
    te = np.flatnonzero(~train)
    med, n = pair_medians(pairs[tr], log_duration[tr], pairs[te])
    out[te, 0], out[te, 1] = med, n
    out[out[:, 1] < 3, 0] = np.nan  # too few rides to say much
    return out


def trip_time_study(
    rides: Rides,
    stations: Stations,
    network: RoadNetwork,
    *,
    test_from_s: int,
    seed: int = 0,
) -> dict[str, object]:
    """Predict ride durations; train on rides before ``test_from_s``, test on the rest.

    Baselines that need no learning: straight-line distance or street distance
    at the typical training speed, and the median of earlier rides between the
    same two stations.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    from .eta import error_metrics

    nodes = station_nodes(network, stations)
    on_map = np.array(
        [
            int(a) in nodes and int(b) in nodes
            for a, b in zip(rides.start_station, rides.end_station, strict=True)
        ]
    )
    rides = rides.take(np.flatnonzero(on_map))
    pairs = set(zip(rides.start_station.tolist(), rides.end_station.tolist(), strict=True))
    km = route_km(network, nodes, pairs)
    routed = np.array(
        [
            (a, b) in km
            for a, b in zip(rides.start_station.tolist(), rides.end_station.tolist(), strict=True)
        ]
    )
    rides = rides.take(np.flatnonzero(routed))
    at = stations.index()
    a = np.array([at[int(s)] for s in rides.start_station])
    b = np.array([at[int(s)] for s in rides.end_station])
    street = np.array(
        [
            km[(x, y)]
            for x, y in zip(rides.start_station.tolist(), rides.end_station.tolist(), strict=True)
        ]
    )
    crow = crow_km(rides, stations)
    absolute_hour = rides.start_s // 3600
    X = np.column_stack(
        [
            street,
            crow,
            rides.hour,
            (absolute_hour // 24 + 3) % 7,
            np.zeros(len(rides)) if rides.electric is None else rides.electric.astype(float),
            stations.lat[a],
            stations.lon[a],
            stations.lat[b],
            stations.lon[b],
        ]
    )
    y = rides.duration_s
    train = rides.start_s < test_from_s
    test = ~train
    if train.sum() < 1000 or test.sum() < 100:
        raise ValueError("not enough rides on the map on each side of the split")

    speed_street = float(np.median(street[train] / y[train]))
    speed_crow = float(np.median(crow[train] / y[train]))
    pair_history: dict[tuple[int, int], list[float]] = {}
    for s0, s1, d in zip(
        rides.start_station[train].tolist(), rides.end_station[train].tolist(), y[train].tolist(),
        strict=True,
    ):  # fmt: skip
        pair_history.setdefault((s0, s1), []).append(d)
    street_guess = street[test] / speed_street
    pair_median = np.array(
        [
            np.median(pair_history[(s0, s1)]) if len(pair_history.get((s0, s1), [])) >= 5 else g
            for s0, s1, g in zip(
                rides.start_station[test].tolist(), rides.end_station[test].tolist(),
                street_guess.tolist(), strict=True,
            )
        ]
    )  # fmt: skip

    def fitted(features: np.ndarray) -> HistGradientBoostingRegressor:
        model = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
        return model.fit(features[train], np.log(y[train]))

    learned = np.exp(fitted(X).predict(X[test]))
    pair_id = a.astype(np.int64) * len(stations.number) + b
    X_pair = np.column_stack([X, pair_history_features(pair_id, np.log(y), train, seed=seed)])
    with_history = np.exp(fitted(X_pair).predict(X_pair[test]))
    observed = y[test]
    metrics = {
        "Straight line at typical speed": error_metrics(crow[test] / speed_crow, observed),
        "Street distance at typical speed": error_metrics(street_guess, observed),
        "Median of earlier rides, same two stations": error_metrics(pair_median, observed),
        "Gradient-boosted trees": error_metrics(learned, observed),
        "Trees + history of the station pair": error_metrics(with_history, observed),
    }
    return {
        "metrics": metrics,
        "rides_train": int(train.sum()),
        "rides_test": int(test.sum()),
        "stations_on_map": len(nodes),
        "typical_kmh": speed_street * 3600,
        "ebike_share_pct": float(X[:, 4].mean() * 100),
    }


def study_markdown(demand: dict[str, dict[str, float]], trips: dict[str, object]) -> str:
    """Both studies as a Markdown report."""
    from .eta import metrics_markdown

    lines = [
        "## Hires per area, an hour ahead",
        "",
        "| Forecast | Poisson deviance | Mean abs. error per square | City-wide error per hour |",
        "|---|---:|---:|---:|",
    ]
    for name, m in demand.items():
        lines.append(
            f"| {name} | {m['poisson_deviance']:.3f} | {m['mae_per_square']:.2f} "
            f"| {m['city_hour_mape_pct']:.1f}% |"
        )
    metrics = trips["metrics"]
    assert isinstance(metrics, dict)
    lines += [
        "",
        "## Ride times",
        "",
        f"{trips['rides_train']:,} rides to learn from, {trips['rides_test']:,} later rides "
        f"to test on, between {trips['stations_on_map']} docking stations on the map. "
        f"Typical speed along the streets: {float(trips['typical_kmh']):.1f} km/h "  # type: ignore[arg-type]
        f"({float(trips['ebike_share_pct']):.0f}% of rides on e-bikes).",  # type: ignore[arg-type]
        "",
        metrics_markdown(metrics),
    ]
    return "\n".join(lines)
