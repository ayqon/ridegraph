"""Download Vienna's daily bike counts and the weather over the same days.

Saves the city's count file (Stadt Wien, CC BY 4.0), the daily weather in
central Vienna from Open-Meteo for every day the file covers, and the
weather forecasts made a day before each day, from Open-Meteo's archive of
previous forecast runs (kept from 2024 on).

    python scripts/fetch_vienna_counts.py --out data/vienna
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

COUNTS = "https://www.wien.gv.at/gogv/l9ogdradverkehrszaehlungen"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECASTS_FROM = "2024-01-01"
HOURLY = ("temperature_2m", "precipitation", "wind_speed_10m", "sunshine_duration")
AGENT = {"User-Agent": "ridegraph (https://github.com/ayqon/ridegraph)"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
        return r.read()


def date_span(text: str) -> tuple[str, str]:
    """First and last day in the count file, whose rows start with YYYYMMDD."""
    stamps = sorted(re.findall(r"^(\d{8});", text, flags=re.M))
    first, last = stamps[0], stamps[-1]
    return (
        f"{first[:4]}-{first[4:6]}-{first[6:]}",
        f"{last[:4]}-{last[4:6]}-{last[6:]}",
    )


def weather_url(start: str, end: str) -> str:
    """Daily weather at the Ring in central Vienna, on Vienna's calendar."""
    query = {
        "latitude": "48.21",
        "longitude": "16.37",
        "start_date": start,
        "end_date": end,
        "daily": "temperature_2m_mean,precipitation_sum,wind_speed_10m_max,sunshine_duration",
        "timezone": "Europe/Vienna",
    }
    return WEATHER + "?" + urllib.parse.urlencode(query)


def forecast_url(start: str, end: str) -> str:
    """Hourly forecasts for central Vienna, each made 24 hours before the hour."""
    query = {
        "latitude": "48.21",
        "longitude": "16.37",
        "start_date": max(start, FORECASTS_FROM),
        "end_date": end,
        "hourly": ",".join(f"{v}_previous_day1" for v in HOURLY),
        "timezone": "Europe/Vienna",
    }
    return PREVIOUS_RUNS + "?" + urllib.parse.urlencode(query)


def daily_from_hourly(hourly: dict) -> dict:
    """Roll hourly forecasts up into the archive's daily format.

    Mean temperature, total rain, strongest wind and total sunshine per local
    day; a day missing any hour of a variable gets None for it.
    """
    days: dict[str, dict[str, list[float]]] = {}
    for i, stamp in enumerate(hourly["time"]):
        day = days.setdefault(stamp[:10], {v: [] for v in HOURLY})
        for v in HOURLY:
            value = hourly[f"{v}_previous_day1"][i]
            if value is not None:
                day[v].append(value)

    def roll(values: list[float], how) -> float | None:
        return how(values) if len(values) >= 23 else None  # 23 when clocks go forward

    out: dict[str, list] = {"time": sorted(days)}
    rules = {
        "temperature_2m_mean": ("temperature_2m", lambda x: sum(x) / len(x)),
        "precipitation_sum": ("precipitation", sum),
        "wind_speed_10m_max": ("wind_speed_10m", max),
        "sunshine_duration": ("sunshine_duration", sum),
    }
    for name, (v, how) in rules.items():
        out[name] = [roll(days[d][v], how) for d in out["time"]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/vienna"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = get(COUNTS)
    (args.out / "counts.csv").write_bytes(raw)
    start, end = date_span(raw.decode("utf-8-sig"))
    (args.out / "weather.json").write_bytes(get(weather_url(start, end)))
    if end >= FORECASTS_FROM:
        hourly = json.loads(get(forecast_url(start, end)))["hourly"]
        daily = {"daily": daily_from_hourly(hourly)}
        (args.out / "weather-forecast.json").write_text(json.dumps(daily))
    print(f"{args.out / 'counts.csv'}: {start} to {end}")


if __name__ == "__main__":
    main()
