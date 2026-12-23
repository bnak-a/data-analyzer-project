"""5- or 10-minute bars, chosen with --bar-minutes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulation import to_bars

ROOT = Path(__file__).resolve().parent.parent


def _run(*args):
    env = {k: v for k, v in os.environ.items() if k != "BAR_MINUTES"}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("flags, minutes, per_day", [([], 5, 78), (["--bar-minutes", "10"], 10, 39)])
def test_dashboard_runs_at_each_bar_size(tmp_path, flags, minutes, per_day):
    p = _run("dashboard_cli.py", "--demo", "--strategies", "reversion", "--paths", "3", "--jobs", "1",
             "--out", str(tmp_path / "index.html"), *flags)
    assert p.returncode == 0, p.stderr
    name = "results.json" if minutes == 5 else "results_10min.json"
    r = json.loads((tmp_path / name).read_text())["reports"][0]
    assert r["bar_minutes"] == minutes and r["bars"] == 60 * per_day
    assert len(r["volatility"]["season"]) == per_day


def test_other_sizes_are_refused():
    assert "invalid choice" in _run("paper_trade.py", "--report", "--bar-minutes", "7").stderr


def test_ten_minute_bars_from_five_minute_prices():
    idx = pd.date_range("2026-12-18 09:35", periods=4, freq="5min")
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    last, first = to_bars(s, 10), to_bars(s, 10, how="first")
    assert last.tolist() == [2, 4] and first.tolist() == [1, 3]
    assert [f"{t:%H:%M}" for t in last.index] == ["09:40", "09:50"]
    assert np.array_equal(last.index, first.index)
