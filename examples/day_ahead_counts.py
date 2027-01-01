"""Forecast tomorrow's count at every counting station from daily counts.

    python scripts/fetch_vienna_counts.py --out data/vienna
    python examples/day_ahead_counts.py data/vienna/counts.csv \
        --weather data/vienna/weather.json

The file needs one row per day: ``Datum;Station;Station;...`` with dates as
YYYYMMDD, as Vienna publishes its bike counts. Other cities' bike counters,
footfall sensors or shop visits can be written the same way. The weather
file must also cover the day ahead (from a forecast) for the weather to be
used; without it the forecast uses the counts and calendar only. Public
holidays are Austria's.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ridegraph.vienna import conditions, forecast_next_day, read_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("counts", type=Path)
    parser.add_argument("--weather", type=Path, help="Open-Meteo daily response")
    args = parser.parse_args()

    counts = read_counts(args.counts)
    extra = None
    if args.weather:
        import numpy as np

        days = np.append(counts.days, counts.days[-1] + 1)
        extra = conditions(days, args.weather)
        if np.isnan(extra[-1, :4]).any():
            print("No weather for the day ahead in that file; using counts and calendar only.")
            extra = None
    date, guess = forecast_next_day(counts, extra)
    print(f"Forecast for {date}:")
    for name, value in sorted(guess.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<28} {value:8,.0f}")
    print(f"  {'All stations':<28} {sum(guess.values()):8,.0f}")


if __name__ == "__main__":
    main()
