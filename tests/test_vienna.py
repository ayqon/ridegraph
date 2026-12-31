"""Vienna bike counters: reading the city's file, holidays, weather and the forecast."""

from __future__ import annotations

import numpy as np

from ridegraph.vienna import read_counts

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
