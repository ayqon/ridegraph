# Real London demand and ride times: Santander Cycles

The London results elsewhere in Ridegraph come from a simulated city,
because taxi and ride-hailing trips in London are not public. TfL's bike
hire scheme is the exception: TfL publishes every Santander Cycles hire,
with the exact docking stations at each end, the times and the duration.
That makes it the best open record of real, door-to-door travel demand in
London, and it is used here for the two questions at the heart of a
ride-hailing system: where will people want to travel in the next hour, and
how long will a journey take?

## Data

| | |
|---|---|
| Period | 1 February to 31 May 2026 (eight fortnightly files from TfL) |
| Hires | 2,987,583 at 788 docking stations |
| Test period | The last two weeks, never seen in training |

Station locations come from TfL's live BikePoint list. A few hires at
stations that have since closed are left out.

## Hires per area, an hour ahead

Every hire is counted against the 500 m square its docking station is in,
giving 383 squares. For each square and each hour of the test fortnight,
the forecast uses only what was known before that hour began.

| Forecast | Poisson deviance | Mean abs. error per square | City-wide error per hour |
|---|---:|---:|---:|
| Last hour repeated | 8.728 | 2.14 | 76.1% |
| Same hour last week | 8.614 | 1.84 | 60.3% |
| Usual for this square and hour of the week | 1.870 | 1.49 | 38.2% |
| Gradient-boosted trees (Poisson) | 1.677 | **1.43** | 34.1% |
| Gradient-boosted trees + weather and holidays | **1.569** | 1.44 | **23.9%** |

The usual count for a square at that hour of the week is already a strong
forecast, and the learned model improves on it by about 10% on Poisson
deviance (the standard measure for counts). It does so by blending the
usual pattern with what has happened in the last few hours, so it reacts
when a day turns out busier or quieter than normal.

**Weather matters most for the city as a whole.** Adding the hour's
temperature, rain and wind (Open-Meteo) and whether the day is a bank
holiday (GOV.UK) cuts the city-wide error per hour from 34.1% to 23.9%, and
the Poisson deviance by a further 6%. A wet hour takes riders off bikes
everywhere at once, which no amount of local history can anticipate. The
error per square barely moves: at the level of one square in one hour,
chance still dominates.

The weather used is what was observed in each hour. A live system would use
the forecast for the coming hour, which an hour ahead is close to it, so
this slightly flatters the weather model.

## Ride times

Rides between two different docking stations, lasting between a minute and
two hours, at between 3 and 30 km/h in a straight line, so leisure loops and
recording errors are left out. Only rides whose two stations lie on the
central London map are used for this part: 519 stations.

| Model | Mean abs. error | Mean abs. % error | 90th pct. % error | Within 10% |
|---|---:|---:|---:|---:|
| Straight line at typical speed | 232 s | 23.2% | 50.0% | 28% |
| Street distance at typical speed | 229 s | 23.2% | 49.8% | 29% |
| Median of earlier rides, same two stations | 212 s | 21.0% | 47.0% | 35% |
| Gradient-boosted trees | **200 s** | **20.9%** | **45.0%** | 32% |

Trained on 1,393,442 rides, tested on 214,765 later ones. The typical speed
along the streets was 13.2 km/h, and 19% of rides were on e-bikes.

Three things stand out. First, **ride times are hard to predict closely**:
even the best model is about 21% off on average, because riders stop,
detour and ride at very different speeds. Second, **history is a strong
baseline**: the median of earlier rides between the same two stations is
almost as good as the model on average. Third, **the model's gain is in the
tail**: it cuts the 90th-percentile error from 47% to 45% and the average
error by 12 seconds a ride, while history is right to within 10% slightly
more often (35% of rides against 32%). A model that also takes the
history of the station pair as an input is the natural next step.

Street distance barely improves on straight-line distance. The road graph
is built for cars; a cycling network with cycle lanes, contraflow lanes and
paths through parks would describe a cyclist's route better.

## What this is useful for

Bike-share operators move bikes between docks every day so that empty docks
are refilled before demand arrives. The hourly forecast is exactly the input
that rebalancing needs, and it is the real-data counterpart of the demand
forecast that steers idle drivers in Ridegraph's dispatch simulator.

## Reproducing

The study runs in GitHub Actions (the *London cycle hire study* workflow,
started by hand), or locally:

```bash
pip install -e ".[ml]"
python -m ridegraph fetch --city london
python -m ridegraph build --city london
python scripts/fetch_cycle_hire.py --weeks 8 --out data/cycles
python -m ridegraph cycle-study \
  --stations data/cycles/bikepoint.json \
  --journeys data/cycles/*JourneyDataExtract*.csv \
  --weather data/cycles/weather.json \
  --holidays data/cycles/bank-holidays.json \
  --test-weeks 2 --out results/cycle-study.json
```

Journey data and docking stations: Transport for London. Powered by TfL Open
Data. Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed
under CC BY 4.0. Bank holidays: GOV.UK, Open Government Licence. Contains OS data © Crown copyright and database rights 2016 and Geomni
UK Map data © and database rights 2019.
