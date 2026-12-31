"""Download Vienna's daily bike counts and the weather over the same days.

Saves the city's count file (Stadt Wien, CC BY 4.0) and the daily weather in
central Vienna from Open-Meteo for every day the file covers.

    python scripts/fetch_vienna_counts.py --out data/vienna
"""

from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request
from pathlib import Path

COUNTS = "https://www.wien.gv.at/gogv/l9ogdradverkehrszaehlungen"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/vienna"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = get(COUNTS)
    (args.out / "counts.csv").write_bytes(raw)
    start, end = date_span(raw.decode("utf-8-sig"))
    (args.out / "weather.json").write_bytes(get(weather_url(start, end)))
    print(f"{args.out / 'counts.csv'}: {start} to {end}")


if __name__ == "__main__":
    main()
