"""Vienna bike counters: reading the city's file, holidays, weather and the forecast."""

from __future__ import annotations

import json

import numpy as np

from ridegraph.vienna import austrian_holidays, conditions, easter, read_counts

CITY_FILE = (
    "\ufeffDatum;Argentinierstraße;Opernring Innen;Opernring Außen;Opernring;Steinitzsteg\r\n"
    "20250102;1159;798;465;1263;392\r\n"
    "20250101;664;479;277;756;0\r\n"
    "20250104;1.151;933;521;1454;\r\n"
)


def day(text: str) -> int:
    return int(np.datetime64(text, "D").astype(np.int64))


def test_reading_the_city_file(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_bytes(CITY_FILE.encode("utf-8"))
    counts = read_counts(path)
    assert counts.names == [
        "Argentinierstraße",
        "Opernring Innen",
        "Opernring Außen",
        "Steinitzsteg",
    ]
    assert counts.days.tolist() == [day("2025-01-01") + i for i in range(4)]
    first = counts.counts[0]
    assert first[0] == 664 and first[1] == 1159 and first[3] == 1151
    assert np.isnan(first[2])  # 3 January is not in the file
    assert np.isnan(counts.counts[3, 0])  # a zero means the counter was down
    assert np.isnan(counts.counts[3, 3])  # and so does an empty cell


def test_easter():
    assert str(easter(2024)) == "2024-03-31"
    assert str(easter(2025)) == "2025-04-20"
    assert str(easter(2026)) == "2026-04-05"


def test_austrian_holidays_2025():
    holidays = austrian_holidays(range(2025, 2026))
    assert len(holidays) == 13
    for text in ("2025-04-21", "2025-05-29", "2025-06-09", "2025-06-19", "2025-10-26"):
        assert day(text) in holidays
    assert day("2025-04-18") not in holidays  # Good Friday is not a public holiday


def test_conditions_line_up_with_the_days(tmp_path):
    path = tmp_path / "weather.json"
    weather = {
        "time": ["2025-04-20", "2025-04-21"],
        "temperature_2m_mean": [14.2, 11.0],
        "precipitation_sum": [0.0, 7.5],
        "wind_speed_10m_max": [20.1, None],
        "sunshine_duration": [36000.0, 7200.0],
    }
    path.write_text(json.dumps({"daily": weather}))
    days = np.array([day("2025-04-19"), day("2025-04-20"), day("2025-04-21")])
    out = conditions(days, path)
    assert np.isnan(out[0, :4]).all()  # no weather for that day
    assert out[1, :4].tolist() == [14.2, 0.0, 20.1, 10.0]
    assert out[2, 1] == 7.5 and np.isnan(out[2, 2]) and out[2, 3] == 2.0
    assert out[:, 4].tolist() == [0.0, 0.0, 1.0]  # Easter Monday


def test_conditions_without_weather_still_know_the_holidays():
    out = conditions(np.array([day("2025-12-24"), day("2025-12-25")]), None)
    assert np.isnan(out[:, :4]).all()
    assert out[:, 4].tolist() == [0.0, 1.0]
