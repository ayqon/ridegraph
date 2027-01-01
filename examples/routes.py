"""Quickest routes, travel-time areas and a delivery round, from Python.

    python examples/routes.py data/central-london.npz

Build the network first with ``python -m ridegraph fetch --city london``
and ``python -m ridegraph build --city london``. Any saved network works;
pass your own coordinates with --from, --to and --stops.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ridegraph.api import RoutingService
from ridegraph.graph import RoadNetwork

KINGS_CROSS = "51.5308,-0.1238"
WATERLOO = "51.5033,-0.1145"
STOPS = "51.5174,-0.1200;51.5308,-0.1238;51.5033,-0.1145;51.5154,-0.1410"


def point(text: str) -> tuple[float, float]:
    lat, lon = (float(x) for x in text.split(","))
    return lat, lon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", type=Path)
    parser.add_argument("--from", dest="a", default=KINGS_CROSS)
    parser.add_argument("--to", dest="b", default=WATERLOO)
    parser.add_argument("--stops", default=STOPS, help="depot first, separated by ;")
    args = parser.parse_args()

    # Loading builds a Customizable Contraction Hierarchy once; after that,
    # any time of day costs a few milliseconds.
    service = RoutingService(RoadNetwork.load(args.network))
    a, b = point(args.a), point(args.b)

    for hour, label in ((8.5, "08:30 on a weekday"), (3.0, "03:00 at night")):
        quickest = service.route(a, b, hour, weekend=False)["features"][0]["properties"]
        print(f"{label}: {quickest['seconds'] / 60:.1f} min, {quickest['metres'] / 1000:.2f} km")

    found = service.route(a, b, 8.5, weekend=False, alternatives_count=1)["features"]
    for feature in found:
        p = feature["properties"]
        print(f"  {p['name']}: {p['seconds'] / 60:.1f} min")

    area = service.reach(a, 8.5, False, (10, 20, 30), arriving=False)
    for band in area["bands"]:
        print(f"Within {band['minutes']} min of the start: {band['area_km2']} km2")

    stops = [point(s) for s in args.stops.split(";")]
    plan = service.tour(stops, 8.5, False, True)
    print(f"Best order for the round ({plan['method']}): {plan['order']}")


if __name__ == "__main__":
    main()
