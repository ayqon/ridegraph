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
