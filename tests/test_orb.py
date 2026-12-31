"""Tests: the vectorized engine against a bar-by-bar port of my first version, the screener, the metrics and the
document sync checks."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orb.backtest import day_matrix, sequential_equity, simulate  # noqa: E402
from orb.metrics import cluster_bootstrap_mean, deflated_sharpe, trade_stats  # noqa: E402
from orb.run_all import SLOTS  # noqa: E402
from orb.screener import screen  # noqa: E402


def loop_orb(g: pd.DataFrame, rr: float, cost: float):
    """My first version's per-day loop (no filters), copied rule for rule."""
    orh, orl = g.iloc[0]["high"], g.iloc[0]["low"]
    rest = g.iloc[1:]
    side = entry = stop = target = exit_px = None
    for _, b in rest.iterrows():
        if side is None:
            if b["close"] > orh:
                side, entry, stop = +1, b["close"] * (1 + cost), orl
                target = entry + rr * (entry - stop)
            elif b["close"] < orl:
                side, entry, stop = -1, b["close"] * (1 - cost), orh
                target = entry - rr * (stop - entry)
        elif side == +1:
            if b["low"] <= stop:
                exit_px = stop * (1 - cost); break
            if b["high"] >= target:
                exit_px = target * (1 - cost); break
        else:
            if b["high"] >= stop:
                exit_px = stop * (1 + cost); break
            if b["low"] <= target:
                exit_px = target * (1 + cost); break
    if side is None:
        return None
    if exit_px is None:
        exit_px = rest.iloc[-1]["close"] * (1 - side * cost)
    return side, side * (exit_px - entry) / abs(entry - stop)


def random_bars(n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-01", periods=n_days):
        px = 100.0
        for t in SLOTS:
            o = px
            c = o * np.exp(rng.normal(0, 0.004))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.002)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.002)))
            rows.append({"date": d.date(), "hhmm": t, "open": o, "high": h, "low": lo, "close": c, "volume": 1000})
            px = c
    return pd.DataFrame(rows)


def test_engine_matches_first_version_loop():
    bars = random_bars()
    m = day_matrix(bars, SLOTS)
    vec = simulate(m, 1, 2.0, 0.0002).set_index("date")
    n = 0
    for d, g in bars.groupby("date"):
        ref = loop_orb(g.reset_index(drop=True), 2.0, 0.0002)
        if ref is None:
            assert d not in vec.index
            continue
        assert vec.loc[d, "side"] == ref[0]
        assert abs(vec.loc[d, "R"] - ref[1]) < 1e-9
        n += 1
    assert n > 100


def test_forced_sides_match_breakout_side():
    m = day_matrix(random_bars(120, 3), SLOTS)
    tr = simulate(m, 1, 2.0, 0.0002)
    lo = simulate(m, 1, 2.0, 0.0002, side_override=np.ones(len(tr), int))
    sh = simulate(m, 1, 2.0, 0.0002, side_override=-np.ones(len(tr), int))
    pick = np.where(tr["side"] == 1, lo["R"], sh["R"])
    assert np.allclose(pick, tr["R"])


def test_screener_filters_and_ranks():
    day = pd.DataFrame({"price": [50, 600, 30, 40], "dollar_volume_musd": [900, 900, 100, 2000],
                        "atr_pct": [3.0, 3.0, 5.0, 2.5]}, index=["A", "B", "C", "D"])
    s = {"price_min": 20, "price_max": 500, "dollar_volume_min_musd": 500, "atr_pct_min": 2.0,
         "watchlist_size": 1, "weights": {"dollar_volume": 0.5, "atr_pct": 0.5}}
    r = screen(day, s)
    assert set(r.index[r["passed"]]) == {"A", "D"}
    assert r.index[r["watchlist"]].tolist() in (["A"], ["D"])


def test_sizing_reproduces_saved_equity():
    p = ROOT / "original_python" / "first_version_orb_trades.csv"
    if not p.exists():
        pytest.skip("course files are local only")
    t = pd.read_csv(p)
    eq = sequential_equity(t["R"], 100000.0, 0.01)["Equity"]
    assert (eq - t["Equity"]).abs().max() < 60       # R is saved rounded to 3 decimals


def test_metrics():
    r = pd.Series([1.0, -1.0, -1.0, 2.0])
    st = trade_stats(r)
    assert st["win_rate"] == 0.5 and st["max_losing_streak"] == 2 and st["profit_factor"] == 1.5
    lo, hi = cluster_bootstrap_mean(pd.Series(np.ones(50)), pd.Series(range(50)), 1000, 1)
    assert lo == hi == 1.0
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.001, 0.01, 2000))
    d = deflated_sharpe(x, rng.normal(0, 0.02, 24))
    assert 0 <= d["dsr"] <= 1 and d["sr0_daily"] > 0


def test_results_and_documents_in_sync():
    res = ROOT / "reports" / "results.json"
    if not res.exists():
        pytest.skip("run python -m orb.run_all first")
    r = json.loads(res.read_text(encoding="utf-8"))
    assert set(r["claims"]) == {f"c{i}" for i in range(1, 9)}
    for cmd in (["tools/render.py", "--check"], ["tools/make_notebook.py", "--check"]):
        if (ROOT / cmd[0]).exists():
            assert subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode == 0
