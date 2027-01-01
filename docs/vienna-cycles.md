# Real Vienna demand: the city's bike counters

The London study uses one city's bike hire records. Vienna publishes a
different kind of open record: how many bikes pass each of its permanent
counting stations every day, going back to 2013. Thirteen years at the same
places make it a good test of a question every demand forecast has to
answer: how much of tomorrow is set by habit, and how much by the weather
and the calendar?

## Data

| | |
|---|---|
| Period | 1 January 2013 to 31 December 2025, one count per station per day |
| Stations | 19 permanent counters, from the Ring and the Danube Canal to the Liesingbach path |
| Training | 2013 to 2024 (4,355 days) |
| Test year | 2025, never seen in training: 6,198 station-days |

A day with a count of zero is treated as a day the counter was down: every
station is on a busy route. The file's Opernring total is left out because
it only adds up the two Opernring counters.

## Bikes per station, a day ahead

For each station and each day of 2025, the forecast uses only what was known
the evening before: the counts so far, the calendar and, for the last model,
that day's weather and whether it is a public holiday. All forecasts are
scored on the same station-days.

| Forecast | Mean abs. % error | 90th pct. % error | Mean abs. error (bikes) | City-wide error per day | On wet days |
|---|---:|---:|---:|---:|---:|
| Same weekday last week | 51.2% | 93.7% | 663 | 40.4% | 111.3% |
| Yesterday repeated | 39.0% | 74.9% | 581 | 30.8% | 74.8% |
| Usual for this station, weekday and month | 43.8% | 67.7% | 647 | 32.9% | 69.0% |
| Gradient-boosted trees | 33.1% | 61.8% | 450 | 24.7% | 77.1% |
| Gradient-boosted trees + weather and holidays | **16.7%** | **33.6%** | **260** | **11.0%** | **21.6%** |
| Same model, given the day-before weather forecast | 17.6% | 35.6% | 274 | 11.8% | 22.3% |

"City-wide" adds up all stations for the day; "wet days" are the 43 days of
2025 with at least 5 mm of rain.

**Vienna's cycling swings far more from day to day than London's bike
hire.** On Wednesday 10 September 2025 the counters recorded about 32,000
bikes; a week earlier, 72,000. None of the forecasts that rely on habit can
see that coming, which is why the usual count for the station, weekday and
month is more than 40% off on an average day, and why yesterday's count
beats last week's: the weather tends to last a day or two.

**The learned model alone cuts the error by about a quarter,** by blending
the usual pattern with the last few days and the last four weeks, which
also follows the growth at stations on new cycle lanes.

**Weather and holidays halve what is left.** Adding the day's mean
temperature, rain, strongest wind, hours of sun (Open-Meteo) and Austria's
public holidays cuts the error per station from 33.1% to 16.7% and the
city-wide error from 24.7% to 11.0%. The model also sees yesterday's
weather, so it knows when yesterday's count was low only because it
rained. That is a much larger gain than in London, where the forecast was
an hour ahead for each 500 m square. A whole day at a counter on a main
route averages away most of the chance that remains at that scale, so what
is left is mostly weather. Wet days show it best: without the weather, the
model expects an ordinary day and is 77% off city-wide; with it, 22%.

**It holds up with real forecasts.** The model learns from the weather that
was observed, but when it forecasts tomorrow it can only know the weather
forecast. The last row is scored that way: for every day of 2025 it is given
the forecast Open-Meteo archived a day earlier, from its record of past
forecast runs, while yesterday's weather, already known by then, stays as
observed. The error per station rises only from 16.7% to 17.6%, and the
city-wide error from 11.0% to 11.8%. The holidays are exact: they are computed
from the calendar, including the Easter-based ones.

## What this is useful for

Cities size cycle lanes, plan winter clearing and judge new routes from
these counts; a reliable day-ahead forecast also tells a bike-share or
delivery fleet in Vienna how much cycling to expect tomorrow. Together with
the London study it shows the same method working on a second country's
open data with no changes beyond reading the file.

## Reproducing

The study runs in GitHub Actions (the *Vienna bike counter study* workflow,
started by hand), or locally:

```bash
pip install -e ".[ml]"
python scripts/fetch_vienna_counts.py --out data/vienna
python -m ridegraph vienna-study \
  --counts data/vienna/counts.csv \
  --weather data/vienna/weather.json \
  --forecast-weather data/vienna/weather-forecast.json \
  --out results/vienna-study.json
```

Bike counts: Stadt Wien, [Radverkehrszählungen
Wien](https://www.data.gv.at/datasets/2e9f926c-f688-4889-856d-5e6935440c28),
licensed under CC BY 4.0. Weather data by
[Open-Meteo.com](https://open-meteo.com/), licensed under CC BY 4.0.
