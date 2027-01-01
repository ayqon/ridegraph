"""Vienna bike counters: reading the city's file, holidays, weather and the forecast."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ridegraph.vienna import (
    Counts,
    austrian_holidays,
    conditions,
    easter,
    forecast_rows,
    forecast_study,
    read_counts,
    study_markdown,
    usual_counts,
)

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


def rainy_city(seed: int = 0) -> tuple[Counts, np.ndarray]:
    """Three years of three stations where rain and holidays keep riders at home."""
    rng = np.random.default_rng(seed)
    days = np.arange(day("2021-01-01"), day("2023-12-31") + 1)
    extra = conditions(days, None)
    extra[:, 0] = 10 + 10 * np.sin((days % 365) / 365 * 2 * np.pi - 1.8)
    extra[:, 1] = rng.gamma(0.4, 5, len(days))
    extra[:, 2], extra[:, 3] = 20.0, 5.0
    weekday = np.where((days + 3) % 7 < 5, 1.5, 0.5)
    level = np.array([2000, 800, 300])[:, None]
    rate = (
        level * weekday * np.exp(0.04 * extra[:, 0] - 0.05 * extra[:, 1]) * (1 - 0.5 * extra[:, 4])
    )
    counts = rng.poisson(rate).astype(float)
    counts[1, 100:130] = np.nan  # a counter down for a month
    return Counts(["a", "b", "c"], days, counts), extra


def test_usual_counts_skip_missing_days():
    days = np.arange(day("2024-01-01"), day("2024-01-15"))  # starts on a Monday
    counts = np.full((1, len(days)), 100.0)
    counts[0, 7] = 300.0
    counts[0, 0] = np.nan
    usual = usual_counts(Counts(["a"], days, counts), np.arange(len(days)))
    assert usual[0, 0, 0] == 300.0  # the Monday that was counted
    assert usual[0, 1, 0] == 100.0


def test_forecast_rows_look_only_backwards():
    city, _ = rainy_city()
    usual = usual_counts(city, np.arange(28, 400))
    X, y, cols = forecast_rows(city, np.array([400, 401]), usual)
    assert X.shape == (6, 7) and len(y) == 6
    assert X[0, 4] == city.counts[0, 399] and X[0, 5] == city.counts[0, 393]
    assert np.isclose(X[0, 6], city.counts[0, 372:400].mean())
    assert cols.tolist() == [400, 401, 400, 401, 400, 401]


def test_weather_makes_the_forecast_better():
    city, extra = rainy_city()
    study = forecast_study(city, test_year=2023, extra=extra)
    f = study["forecasts"]
    assert study["days_tested"] == 365
    trees = f["Gradient-boosted trees"]["city_day_pct"]
    assert f["Gradient-boosted trees + weather and holidays"]["city_day_pct"] < trees / 2
    report = study_markdown(study)
    assert "On wet days" in report and "Yesterday repeated" in report


def test_vienna_study_command(tmp_path, capsys):
    from ridegraph.__main__ import main

    city, extra = rainy_city()
    lines = ["Datum;" + ";".join(city.names)]
    for i, d in enumerate(city.days.astype("datetime64[D]")):
        cells = ["" if np.isnan(v) else str(int(v)) for v in city.counts[:, i]]
        lines.append(str(d).replace("-", "") + ";" + ";".join(cells))
    path = tmp_path / "counts.csv"
    path.write_text("\n".join(lines))
    out = tmp_path / "results" / "vienna.json"
    assert main(["vienna-study", "--counts", str(path), "--out", str(out)]) == 0
    study = json.loads(out.read_text())
    assert study["test_year"] == 2023 and study["stations"] == 3
    assert "Usual for this station" in out.with_suffix(".md").read_text()


def test_scoring_with_the_day_before_forecast():
    city, extra = rainy_city()
    forecast = extra.copy()
    rng = np.random.default_rng(1)
    forecast[:, 1] = np.maximum(0, extra[:, 1] + rng.normal(0, 3, len(extra)))  # rain is hard
    forecast[:300] = np.nan  # no forecasts archived early on
    study = forecast_study(city, test_year=2023, extra=extra, forecast=forecast)
    f = study["forecasts"]
    observed = f["Gradient-boosted trees + weather and holidays"]["city_day_pct"]
    real = f["Same model, given the day-before weather forecast"]["city_day_pct"]
    assert observed < real < f["Gradient-boosted trees"]["city_day_pct"]


def test_forecast_next_day():
    from ridegraph.vienna import forecast_next_day

    city, extra = rainy_city()
    city.counts[2, -40:] = np.nan  # station "c" stopped counting
    ahead = np.vstack([extra, extra[-1:]])
    date, guess = forecast_next_day(city, ahead)
    assert date == "2024-01-01" and set(guess) == {"a", "b"}
    assert 0.3 < guess["a"] / np.nanmean(city.counts[0, -28:]) < 3
    with pytest.raises(ValueError):
        forecast_next_day(city, extra)  # no row for the day ahead


def test_city_totals_by_day_for_charts():
    city, extra = rainy_city()
    study = forecast_study(city, test_year=2023, extra=extra)
    by_day = study["city_by_day"]
    assert by_day["dates"][0] == "2023-01-01" and len(by_day["dates"]) == 365
    assert len(by_day["Counted"]) == len(by_day["Yesterday repeated"]) == 365
    assert by_day["Counted"][0] == np.nansum(city.counts[:, 730])  # 1 January 2023


def test_daily_totals_group_rows_by_day():
    from ridegraph.vienna import daily_totals

    # Rows come station by station, not day by day.
    days, totals = daily_totals(np.array([1.0, 2.0, 10.0, 20.0]), np.array([5, 6, 5, 6]))
    assert days.tolist() == [5, 6] and totals.tolist() == [11.0, 22.0]
