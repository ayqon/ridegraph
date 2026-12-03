"""Download the latest weeks of Santander Cycles journeys and the docking stations.

Lists TfL's cycling data bucket, picks the newest weekly journey files, and
saves them with the current list of docking stations from the TfL API, the
hourly weather in central London over the same dates (Open-Meteo) and the UK
bank holidays (GOV.UK).

    python scripts/fetch_cycle_hire.py --weeks 8 --out data/cycles
"""

from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk/"
FILES = "https://cycling.data.tfl.gov.uk/"
STATIONS = "https://api.tfl.gov.uk/BikePoint"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
HOLIDAYS = "https://www.gov.uk/bank-holidays.json"
AGENT = {"User-Agent": "ridegraph (https://github.com/ayqon/ridegraph)"}
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
        return r.read()


def journey_files() -> list[str]:
    """Every weekly journey file in the bucket, oldest first by TfL's own numbering."""
    keys: list[str] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": "usage-stats/"}
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(get(BUCKET + "?" + urllib.parse.urlencode(query)))
        keys += [k.text or "" for k in root.findall("s3:Contents/s3:Key", NS)]
        token_el = root.find("s3:NextContinuationToken", NS)
        if token_el is None:
            break
        token = token_el.text
    numbered = []
    for key in keys:
        m = re.match(r"usage-stats/(\d+)JourneyDataExtract.*\.csv$", key)
        if m:
            numbered.append((int(m.group(1)), key))
    return [key for _, key in sorted(numbered)]


def date_span(keys: list[str]) -> tuple[str, str]:
    """First and last day covered by files like ``437JourneyDataExtract01Feb2026-14Feb2026``."""
    from datetime import datetime

    days = []
    for key in keys:
        for text in re.findall(r"(\d{2}[A-Za-z]{3}\d{4})", Path(key).name):
            days.append(datetime.strptime(text, "%d%b%Y").date())
    return min(days).isoformat(), max(days).isoformat()


def weather_url(start: str, end: str) -> str:
    """Hourly weather in central London, on London's clock like the journey files."""
    query = {
        "latitude": "51.51",
        "longitude": "-0.13",
        "start_date": start,
        "end_date": end,
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "timezone": "Europe/London",
    }
    return WEATHER + "?" + urllib.parse.urlencode(query)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weeks", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("data/cycles"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bikepoint.json").write_bytes(get(STATIONS))
    latest = journey_files()[-args.weeks :]
    start, end = date_span(latest)
    (args.out / "weather.json").write_bytes(get(weather_url(start, end)))
    (args.out / "bank-holidays.json").write_bytes(get(HOLIDAYS))
    for key in latest:
        target = args.out / Path(key).name
        if not target.exists():
            target.write_bytes(get(FILES + urllib.parse.quote(key)))
        print(target)


if __name__ == "__main__":
    main()
