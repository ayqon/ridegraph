"""Learned arrival times: train the model, then ask for routes with it.

    python examples/learned_eta.py data/central-london.npz --trips 20000

The model learns how far real driving drifts from the route's own travel
time (junctions, turns, lights, busy areas) from simulated trips, and gives
an arrival window that covers about 80% of trips. ``python -m ridegraph
eta-train`` does the same from the command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ridegraph.api import RoutingService
from ridegraph.eta import train
from ridegraph.graph import RoadNetwork


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", type=Path)
    parser.add_argument("--trips", type=int, default=20_000)
    parser.add_argument("--from", dest="a", default="51.5308,-0.1238")
    parser.add_argument("--to", dest="b", default="51.5033,-0.1145")
    args = parser.parse_args()

    network = RoadNetwork.load(args.network)
    result = train(network, trips=args.trips, gnn_epochs=0, log=lambda m: None)
    best = result.metrics["Gradient-boosted trees"]
    print(f"Learned on {result.trips:,} trips: {best['mape_pct']:.1f}% mean error on new ones")

    service = RoutingService(network, result.model_json)
    a = tuple(float(x) for x in args.a.split(","))
    b = tuple(float(x) for x in args.b.split(","))
    route = service.route(a, b, 17.5, weekend=False)["features"][0]["properties"]
    eta = route["learned_eta"]
    low, high = eta["window_seconds"]
    print(f"Route's own time at 17:30: {route['seconds'] / 60:.1f} min")
    print(
        f"Learned arrival time: {eta['seconds'] / 60:.1f} min, "
        f"window {low / 60:.1f} to {high / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
