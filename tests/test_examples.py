"""The scripts in examples/ run, on a small synthetic city."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ridegraph.synthetic import grid_network

ROOT = Path(__file__).resolve().parent.parent
# Points inside a 30 x 30 grid of 100 m blocks starting at 51.515, -0.12.
A, B = "51.5160,-0.1190", "51.5400,-0.0850"
STOPS = "51.5160,-0.1190;51.5300,-0.1100;51.5400,-0.0850;51.5200,-0.0900"


def run(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, timeout=300, cwd=ROOT
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


@pytest.fixture(scope="module")
def city(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("city") / "grid.npz"
    grid_network(30, 30, seed=4).save(path)
    return path


def test_routes_example(city):
    out = run("examples/routes.py", str(city), "--from", A, "--to", B, "--stops", STOPS)
    assert "08:30 on a weekday" in out and "Within 30 min" in out and "Best order" in out


def test_learned_eta_example(city):
    pytest.importorskip("sklearn")
    out = run("examples/learned_eta.py", str(city), "--trips", "1500", "--from", A, "--to", B)
    assert "Learned arrival time" in out and "window" in out


def test_day_ahead_counts_example(tmp_path):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    days = np.arange(np.datetime64("2023-01-01"), np.datetime64("2024-06-30"))
    lines = ["Datum;Ring;Canal"]
    for d in days:
        lines.append(f"{str(d).replace('-', '')};{rng.poisson(2000)};{rng.poisson(600)}")
    path = tmp_path / "counts.csv"
    path.write_text("\n".join(lines))
    out = run("examples/day_ahead_counts.py", str(path))
    assert "Forecast for 2024-06-30" in out and "All stations" in out
