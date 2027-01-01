---
title: "Ridegraph: routing, arrival-time prediction and demand forecasting on real city road networks"
tags:
  - Python
  - JavaScript
  - routing
  - shortest paths
  - contraction hierarchies
  - OpenStreetMap
  - travel-time prediction
  - demand forecasting
authors:
  - name: Ioannis Konstantinou
    orcid: 0009-0000-2007-0581
    affiliation: 1
affiliations:
  - name: Independent researcher, United Kingdom
    index: 1
date: 1 January 2027
bibliography: paper.bib
---

# Summary

Ride-hailing, delivery and maps services answer three questions at scale:
what is the quickest legal route between two points, when will the trip
arrive, and how much demand will there be in each part of the city in the
next hour or day. Ridegraph is an open-source Python package, with a
matching engine in browser JavaScript, that implements all three on real
OpenStreetMap road networks [@haklay2008] and evaluates them on public
trip and count data. It builds road graphs for central London, Nicosia and
Manhattan with speed limits, a time-of-day traffic model, traffic lights,
turn costs and legal turn restrictions, including those that run through a
stretch of road rather than a single junction. It provides Dijkstra's
algorithm [@dijkstra1959], A\* [@hart1968], bidirectional search,
Contraction Hierarchies [@geisberger2008] and Customizable Contraction
Hierarchies [@dibbelt2016] on the same graph, a learned arrival-time model
with a calibrated arrival window, and demand forecasters that use weather
and public holidays. The same engine runs server-side as an HTTP API and
client-side in a web page at <https://ridegraph.dev>, where every method can
be compared on a live map.

# Statement of need

Production routing engines such as OSRM [@luxen2011] are fast and complete,
but they are large C++ systems built to serve routes, not to be read,
modified or used to test a new idea about travel time or demand. Graph
libraries in Python are easy to read but lack the preprocessing techniques
that make road routing fast, and the surrounding models (traffic by hour,
turn costs, arrival-time correction, demand) are usually absent or
proprietary. Researchers and students who want to ask, for example, how much
a learned model improves on a router's own travel time, or how much of a
city's cycling demand is explained by the weather, have to assemble the
whole pipeline themselves.

Ridegraph is aimed at that gap: it is small enough to read (about 10,000
lines of Python and 4,400 of JavaScript), complete enough to run on real
cities, and it ships with reproducible studies on public data. Each study
compares a learned model against simple forecasts that need no model, trains
on an earlier period and tests on a later one it never saw, and runs in a
workflow that anyone can start again on the latest data.

# Design

Road networks are stored as compressed sparse row graphs. Turn costs and
turn restrictions use an edge-expanded graph [@geisberger2011turns], in
which each road segment is a node and each manoeuvre an edge. Restrictions
at a junction are edges that are never created. Restrictions through a
stretch of road are handled by copying the segments of the stretch: a driver
who enters it from the restricted road moves onto the copies, which lack the
banned way out, while everyone else drives the originals. In central London
this obeys 1,032 banned turns at junctions and 110 restricted stretches. The
browser engine rebuilds exactly the same graph from exported arrays, and a
test checks both implementations against each other and against an
independent search that tracks recent history instead of copying segments.

Queries at any time of day run on a Customizable Contraction Hierarchy:
the road layout is ordered once by nested dissection, and a new set of
travel times is loaded in tens of milliseconds. On 1,000 random London
trips, Ridegraph's travel times agree with OSRM's within 1% for 84% of
trips, with the same roads and speeds.

Arrival times are predicted with gradient-boosted trees
[@pedregosa2011] that learn the ratio between the observed trip time and the
router's own estimate from features of the route (length by road class,
turns, lights, time of day). A graph neural network [@kipf2017] is included
for comparison. The arrival window comes from conformalized quantile
regression [@romano2019]. The trees are exported as arrays so the browser
can evaluate the same model.

# Research use and evaluation

Three studies on public data are included, each with a documentation page
and a workflow to reproduce it. All errors are mean absolute percentages on
the held-out period.

**Arrival times on New York taxi trips.** On TLC yellow taxi trips
[@nyctlc], training on January to March 2025 and testing on April, the
router's own travel time is 43% off; the median time for the same pair of
taxi zones is 31% off, and the learned model 28%.

**Cycle hire demand and ride times in London.** On three million
Santander Cycles hires from February to May 2026 [@tflcycles], forecasting
city-wide hires an hour ahead, the usual count for the hour of the week is
38% off per hour, gradient-boosted trees 34%, and the same model with
weather [@zippenfenig2023] and bank holidays 23%. For ride times between
docking stations, a model that combines the route with the history of the
station pair is 19.8% off, against 20.9% for that history alone.

**Day-ahead counts in Vienna.** On Stadt Wien's daily counts at 19
permanent bike counters from 2013 to 2025 [@wiencounts], training on 2013
to 2024 and forecasting each day of 2025 a day ahead, the usual count for
the station, weekday and month is 43.8% off per station; gradient-boosted
trees reduce this to 33.1%, and adding weather and public holidays to
16.7%. Scored as it would run in practice, given only the weather forecast
made a day earlier (from Open-Meteo's archive of past forecast runs), the
error is 17.6% per station and 11.8% for the city-wide daily total.

The studies share one method and one code base, so the same forecaster can
be applied to other daily counts in the same format, such as other cities'
bike counters or footfall sensors.

# AI usage disclosure

The author designed the software and its studies, and used Claude
(Anthropic), through Claude Code, as a coding assistant for parts of the
code, tests and documentation. All contributions were reviewed and tested
by the author, and every reported figure comes from the included workflows
on public data.

# Acknowledgements

Map data © OpenStreetMap contributors. Trip data from the New York City Taxi
and Limousine Commission, journey data powered by TfL Open Data, and bike
counts from Stadt Wien under CC BY 4.0. Weather data by Open-Meteo.com,
under CC BY 4.0.

# References
