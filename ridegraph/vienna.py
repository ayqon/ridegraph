"""Real Vienna cycling from the city's permanent bike counters.

Stadt Wien publishes how many bikes pass each of its permanent counting
stations every day, back to 2013. It is a long, clean record of demand in an
Austrian city, which makes it a good test of how far weather and public
holidays explain the day-to-day swings: the study forecasts tomorrow's count
at every station.

Source: Stadt Wien, "Radverkehrszählungen Wien" on data.gv.at, licensed
CC BY 4.0. Daily counts per station, one CSV file:
https://www.wien.gv.at/gogv/l9ogdradverkehrszaehlungen
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Columns that are the sum of two other columns in the same file.
SUMS = {"Opernring": ("Opernring Innen", "Opernring Außen")}


@dataclass
class Counts:
    """Bikes counted per station and day.

    ``days`` are whole days since 1970-01-01, consecutive. ``counts`` is
    (stations, days); NaN where a station was not counting.
    """

    names: list[str]
    days: np.ndarray
    counts: np.ndarray


def _number(text: str) -> float:
    text = text.strip().replace(".", "")  # "1.151" is 1151
    return float(text) if text else np.nan


def read_counts(path: str | Path) -> Counts:
    """Read the city's CSV: ``Datum;Station;Station;...`` with dates as YYYYMMDD.

    A zero is read as missing. Every station is on a busy route, so a day
    with no bikes at all means the counter was down, not that nobody rode.
    Columns that only add up two others (the Opernring total) are dropped.
    """
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    header = [name.strip() for name in lines[0].split(";")]
    names = header[1:]
    rows: dict[int, list[float]] = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = line.split(";")
        stamp = cells[0].strip()
        day = int(np.datetime64(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", "D").astype(np.int64))
        values = [_number(c) for c in cells[1 : len(names) + 1]]
        rows[day] = values + [np.nan] * (len(names) - len(values))
    first, last = min(rows), max(rows)
    days = np.arange(first, last + 1, dtype=np.int64)
    counts = np.full((len(names), len(days)), np.nan)
    for day, values in rows.items():
        counts[:, day - first] = values
    counts[counts == 0] = np.nan
    keep = [i for i, n in enumerate(names) if not (n in SUMS and set(SUMS[n]) <= set(names))]
    return Counts([names[i] for i in keep], days, counts[keep])


# -- public holidays ----------------------------------------------------------------


def easter(year: int) -> np.datetime64:
    """Easter Sunday in the Gregorian calendar (the anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D")


# Fixed public holidays in Austria (month, day): New Year, Epiphany, Labour
# Day, Assumption, National Day, All Saints, Immaculate Conception, Christmas
# and St Stephen's Day.
FIXED_HOLIDAYS = ((1, 1), (1, 6), (5, 1), (8, 15), (10, 26), (11, 1), (12, 8), (12, 25), (12, 26))
# Days after Easter Sunday: Easter Monday, Ascension, Whit Monday, Corpus Christi.
EASTER_HOLIDAYS = (1, 39, 50, 60)


def austrian_holidays(years: range) -> set[int]:
    """Austria's public holidays in those years, as days since 1970-01-01."""
    out = set()
    for year in years:
        for month, day in FIXED_HOLIDAYS:
            out.add(int(np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D").astype(np.int64)))
        sunday = easter(year)
        for offset in EASTER_HOLIDAYS:
            out.add(int(sunday.astype(np.int64)) + offset)
    return out


# -- weather ------------------------------------------------------------------------

WEATHER = ("temperature_2m_mean", "precipitation_sum", "wind_speed_10m_max", "sunshine_duration")
CONDITIONS = ("temperature_c", "rain_mm", "wind_kmh", "sunshine_h", "public_holiday")


def conditions(days: np.ndarray, weather_path: str | Path | None) -> np.ndarray:
    """Weather and holidays for each day, one row per day (columns: ``CONDITIONS``).

    The weather comes from an Open-Meteo daily archive response for central
    Vienna: mean temperature, total rain, strongest wind and hours of sun.
    It is what was observed that day; a live system would use the forecast
    made the evening before, which is close but not the same.
    """
    out = np.full((len(days), len(CONDITIONS)), np.nan)
    if weather_path is not None:
        data = json.loads(Path(weather_path).read_text())["daily"]
        at = {int(d): i for i, d in enumerate(days)}
        stamps = np.array(data["time"], dtype="datetime64[D]").astype(np.int64).tolist()
        for k, name in enumerate(WEATHER):
            for stamp, value in zip(stamps, data[name], strict=True):
                if stamp in at and value is not None:
                    out[at[stamp], k] = value
        out[:, 3] /= 3600  # Open-Meteo gives sunshine in seconds
    years = np.asarray(days).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    holidays = austrian_holidays(range(int(years.min()), int(years.max()) + 1))
    out[:, 4] = np.isin(days, list(holidays)).astype(float)
    return out


# -- forecasting tomorrow's count ---------------------------------------------------

FEATURES = (
    "station",
    "weekday",
    "day_of_year",
    "usual",  # mean count for this station, weekday and month in the training years
    "yesterday",
    "last_week",  # same weekday a week earlier
    "last_four_weeks",  # mean over the 28 days before, which follows new cycle lanes
)
WET_MM = 5.0  # a day with at least this much rain counts as wet


def _calendar(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = days.astype("datetime64[D]")
    weekday = (days + 3) % 7  # 1970-01-01 was a Thursday; Monday is 0
    month = dates.astype("datetime64[M]").astype(int) % 12
    day_of_year = (dates - dates.astype("datetime64[Y]")).astype(int)
    return weekday, month, day_of_year


def usual_counts(counts: Counts, train: np.ndarray) -> np.ndarray:
    """Mean count per station, weekday and month over the training days: (stations, 7, 12)."""
    weekday, month, _ = _calendar(counts.days)
    out = np.full((len(counts.names), 7, 12), np.nan)
    for w in range(7):
        for m in range(12):
            cols = train[(weekday[train] == w) & (month[train] == m)]
            if len(cols):
                block = counts.counts[:, cols]
                seen = (~np.isnan(block)).sum(axis=1)
                total = np.nansum(block, axis=1)
                out[:, w, m] = np.where(seen > 0, total / np.maximum(seen, 1), np.nan)
    return out


def forecast_rows(
    counts: Counts,
    days: np.ndarray,
    usual: np.ndarray,
    extra: np.ndarray | None = None,
    today: np.ndarray | None = None,
    *,
    with_counts_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features and targets for every station on the given day indices.

    Returns (X, y, day index per row), keeping only rows with a count to
    predict (all rows if not ``with_counts_only``). Days must be at least 28
    into the record. ``today``, if given,
    replaces ``extra`` for the day being forecast (the weather forecast made
    the day before), while yesterday's weather still comes from ``extra``.
    """
    n = len(counts.names)
    c = counts.counts
    weekday, month, day_of_year = _calendar(counts.days)
    stations = np.repeat(np.arange(n), len(days))
    cols = np.tile(days, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a station down for 28 days
        window = np.stack([np.nanmean(c[:, d - 28 : d], axis=1) for d in days], axis=1)
    X = np.column_stack(
        [
            stations,
            weekday[cols],
            day_of_year[cols],
            usual[stations, weekday[cols], month[cols]],
            c[stations, cols - 1],
            c[stations, cols - 7],
            window.reshape(-1),
        ]
    ).astype(float)
    if extra is not None:
        # Yesterday's weather too: it explains a low or high "yesterday" count.
        now = extra if today is None else today
        X = np.column_stack([X, now[cols], extra[cols - 1, :4]])
    y = c[stations, cols]
    keep = ~np.isnan(y) if with_counts_only else np.ones(len(y), dtype=bool)
    return X[keep], y[keep], cols[keep]


def daily_totals(values: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum of ``values`` per day index: (the days, in order, and their totals)."""
    days, which = np.unique(cols, return_inverse=True)
    return days, np.bincount(which, weights=values, minlength=len(days))


def _errors(y: np.ndarray, mu: np.ndarray, cols: np.ndarray, wet: np.ndarray | None) -> dict:
    pct = np.abs(mu - y) / y * 100
    out = {
        "mape_pct": float(np.mean(pct)),
        "p90_pct": float(np.percentile(pct, 90)),
        "mae_bikes": float(np.mean(np.abs(mu - y))),
    }
    order, city = daily_totals(y, cols)
    _, guess = daily_totals(mu, cols)
    city_pct = np.abs(guess - city) / city * 100
    out["city_day_pct"] = float(np.mean(city_pct))
    if wet is not None:
        on_wet = wet[order]
        out["city_wet_day_pct"] = float(np.mean(city_pct[on_wet])) if on_wet.any() else np.nan
    return out


def _fit(X: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        categorical_features=[0],
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    return model.fit(X, y)


def forecast_study(
    counts: Counts,
    *,
    test_year: int,
    seed: int = 0,
    extra: np.ndarray | None = None,
    forecast: np.ndarray | None = None,
) -> dict[str, object]:
    """Forecast each station's count a day ahead; train on earlier years, test on one.

    Compared with three forecasts that need no model: the usual count for
    that station, weekday and month, the same weekday a week earlier, and
    yesterday repeated. All are scored on the same station-days: those where
    every one of them has a value. With ``extra`` (see ``conditions``), a
    second model also sees the weather and public holidays. With
    ``forecast`` too (the same columns, from weather forecasts made a day
    ahead), that model is also scored as it would run for real: trained on
    the observed weather, but given only the forecast for the day ahead.
    """
    years = counts.days.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    index = np.arange(len(counts.days))
    train = index[(index >= 28) & (years < test_year)]
    test = index[(index >= 28) & (years == test_year)]
    if len(train) < 365 or len(test) == 0:
        raise ValueError("need at least a year of training data and some days in the test year")
    usual = usual_counts(counts, train)

    def fitted(X: np.ndarray, y: np.ndarray):
        return _fit(X, y, seed)

    X_train, y_train, _ = forecast_rows(counts, train, usual)
    X_test, y_test, cols = forecast_rows(counts, test, usual)
    fair = ~np.isnan(X_test[:, 3:6]).any(axis=1)
    if extra is not None and forecast is not None:
        fair &= ~np.isnan(forecast[cols, :4]).any(axis=1)  # days with a forecast
    forecasts = {
        "Same weekday last week": X_test[:, 5],
        "Yesterday repeated": X_test[:, 4],
        "Usual for this station, weekday and month": X_test[:, 3],
        "Gradient-boosted trees": fitted(X_train, y_train).predict(X_test),
    }
    wet = None
    if extra is not None:
        Xw_train, _, _ = forecast_rows(counts, train, usual, extra)
        Xw_test, _, _ = forecast_rows(counts, test, usual, extra)
        model = fitted(Xw_train, y_train)
        forecasts["Gradient-boosted trees + weather and holidays"] = model.predict(Xw_test)
        if forecast is not None:
            today = forecast.copy()
            today[:, 4:] = extra[:, 4:]  # holidays are known in advance
            Xf_test, _, _ = forecast_rows(counts, test, usual, extra, today)
            forecasts["Same model, given the day-before weather forecast"] = model.predict(Xf_test)
        wet = extra[:, 1] >= WET_MM
    results = {
        name: _errors(y_test[fair], mu[fair], cols[fair], wet) for name, mu in forecasts.items()
    }
    # City-wide totals per test day, for charts: what was counted and each forecast.
    order, counted = daily_totals(y_test[fair], cols[fair])
    by_day = {"dates": [str(d) for d in counts.days[order].astype("datetime64[D]")]}
    by_day["Counted"] = counted.round().tolist()
    for name, mu in forecasts.items():
        by_day[name] = daily_totals(mu[fair], cols[fair])[1].round().tolist()
    return {
        "stations": len(counts.names),
        "train_days": len(train),
        "test_year": test_year,
        "station_days_tested": int(fair.sum()),
        "days_tested": len(np.unique(cols[fair])),
        "wet_days_tested": int(wet[np.unique(cols[fair])].sum()) if wet is not None else 0,
        "forecasts": results,
        "city_by_day": by_day,
    }


def forecast_next_day(
    counts: Counts, extra: np.ndarray | None = None, *, seed: int = 0
) -> tuple[str, dict[str, float]]:
    """Each station's count for the day after the last one in ``counts``.

    Trains on the whole record and returns the date and a forecast per
    station that counted at least once in the last 28 days. ``extra``, if
    given, has the columns of ``conditions`` with one row per day of
    ``counts`` plus one more for the day ahead, whose weather should come
    from a forecast. Works for any daily counts, not only Vienna's.
    """
    n = len(counts.days)
    if n < 28 + 365:
        raise ValueError("need at least a year and four weeks of daily counts")
    if extra is not None and len(extra) != n + 1:
        raise ValueError("extra needs one row per day of counts, plus the day ahead")
    ahead = Counts(
        counts.names,
        np.append(counts.days, counts.days[-1] + 1),
        np.hstack([counts.counts, np.full((len(counts.names), 1), np.nan)]),
    )
    train = np.arange(28, n)
    usual = usual_counts(ahead, train)
    X, y, _ = forecast_rows(ahead, train, usual, extra)
    model = _fit(X, y, seed)
    X_next, _, _ = forecast_rows(ahead, np.array([n]), usual, extra, with_counts_only=False)
    active = ~np.isnan(X_next[:, 6])  # counted in the last four weeks
    guess = model.predict(X_next)
    date = str(ahead.days[-1].astype("datetime64[D]"))
    return date, {counts.names[i]: float(guess[i]) for i in range(len(counts.names)) if active[i]}


def study_markdown(study: dict) -> str:
    """The forecast study as a Markdown report."""
    forecasts = study["forecasts"]
    wet = study["wet_days_tested"] > 0
    lines = [
        f"## Bikes per counting station, a day ahead ({study['test_year']})",
        "",
        f"{study['stations']} stations, {study['train_days']:,} days to learn from, "
        f"{study['station_days_tested']:,} station-days tested over {study['days_tested']} days"
        + (f", {study['wet_days_tested']} of them wet (5 mm of rain or more)." if wet else "."),
        "",
        "| Forecast | Mean abs. % error | 90th pct. % error | Mean abs. error (bikes) "
        "| City-wide error per day |" + (" On wet days |" if wet else ""),
        "|---|---:|---:|---:|---:|" + ("---:|" if wet else ""),
    ]
    for name, m in forecasts.items():
        row = (
            f"| {name} | {m['mape_pct']:.1f}% | {m['p90_pct']:.1f}% | {m['mae_bikes']:.0f} "
            f"| {m['city_day_pct']:.1f}% |"
        )
        if wet:
            row += f" {m['city_wet_day_pct']:.1f}% |"
        lines.append(row)
    return "\n".join(lines)
