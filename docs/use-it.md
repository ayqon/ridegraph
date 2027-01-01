# Use it in your own project

Ridegraph can be used three ways: as a Python package, as an HTTP service
your app calls, or as a set of forecasters for your own data. The scripts in
[`examples/`](https://github.com/ayqon/ridegraph/tree/main/examples) show
each one end to end, and CI runs them on every change, so they keep working.

## Install and get a city

```bash
git clone https://github.com/ayqon/ridegraph && cd ridegraph
pip install -e ".[ml,api]"
python -m ridegraph fetch --city london    # or nicosia, new-york
python -m ridegraph build --city london
```

`build` writes `data/central-london.npz`, the road network every example
loads. It takes a minute or two for central London.

## Routes, travel-time areas and delivery rounds

[`examples/routes.py`](https://github.com/ayqon/ridegraph/blob/main/examples/routes.py)
loads the network once, then answers at any time of day:

```python
from ridegraph.api import RoutingService
from ridegraph.graph import RoadNetwork

service = RoutingService(RoadNetwork.load("data/central-london.npz"))
kings_cross, waterloo = (51.5308, -0.1238), (51.5033, -0.1145)

route = service.route(kings_cross, waterloo, 8.5, weekend=False)
print(route["features"][0]["properties"]["seconds"])  # quickest, 08:30

service.reach(kings_cross, 8.5, False, (10, 20, 30), arriving=False)
service.tour([kings_cross, waterloo, (51.5154, -0.1410)], 8.5, False, True)
```

Routes come back as GeoJSON, ready for any web map. Loading takes a few
seconds; each query after that takes milliseconds.

## Learned arrival times

[`examples/learned_eta.py`](https://github.com/ayqon/ridegraph/blob/main/examples/learned_eta.py)
trains the arrival-time model and passes it to the same service, which then
adds a learned arrival time and an arrival window (covering about 80% of
trips) to every route. The model is a plain JSON file, so it can be trained
once and loaded by the HTTP service with `RIDEGRAPH_ETA_MODEL`.

## As an HTTP service

```bash
python -m ridegraph serve            # or: docker build -t ridegraph . && docker run -p 8000:8000 ridegraph
curl "localhost:8000/route?from=51.5308,-0.1238&to=51.5033,-0.1145&at=08:30"
```

Every endpoint is described in [HTTP API](http-api.md), and the running
service serves interactive documentation at `/docs`.

## Day-ahead forecasts for your own counts

[`examples/day_ahead_counts.py`](https://github.com/ayqon/ridegraph/blob/main/examples/day_ahead_counts.py)
forecasts tomorrow's count at every counting station from a file of daily
counts, one row per day and one column per station, in the shape Vienna
publishes its bike counts. Bike counters in other cities, footfall sensors
or daily visits to a set of shops can be written the same way:

```python
from ridegraph.vienna import forecast_next_day, read_counts

date, forecast = forecast_next_day(read_counts("counts.csv"))
```

With a weather file that also covers the day ahead, the forecast uses the
weather too (see [Vienna bike counters](vienna-cycles.md) for how much that
helps). Public holidays are Austria's for now.

## Citing

If Ridegraph helps your work, please cite it: the repository's
`CITATION.cff` has the details, and GitHub shows a "Cite this repository"
button.
