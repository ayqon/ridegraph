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
