"""The opening range breakout, run on whole matrices of days at once.

For one stock, each regular session becomes a row of a (days x 26) matrix of 15-minute bars (early closes are padded
with NaN). The rules, as in my first version:

1. The first `or_bars` bars set the opening range: its high, its low and the close of its last bar.
2. Skip the day if the range is under `or_min_pct` of that close, over `or_max_atr` times the ATR, or if the volume
   test fails (filters can be switched off).
3. Go long at the close of the first later bar that closes above the range high, or short at the close of the first
   bar that closes below the range low. Costs are taken off the entry and the exit price.
4. The stop is the other side of the range; the target is `reward_risk` times the risk (entry to stop).
5. From the next bar on, exit at the stop if a bar touches it, else at the target if a bar touches it (the stop is
   checked first when one bar touches both). Anything still open goes out at the last bar's close.

R is the trade's profit per share over its risk per share, so a stopped trade is close to -1 and a target is about +2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BARS = 26     # 09:30 to 15:45, labelled by bar start


def day_matrix(bars: pd.DataFrame, slots: list[str]) -> dict:
    """Turn one stock's regular-session bars into day x slot matrices for open, high, low, close and volume."""
    pos = {t: i for i, t in enumerate(slots)}
    days = np.array(sorted(bars["date"].unique()))
    di = pd.Index(days).get_indexer(bars["date"])
    si = bars["hhmm"].map(pos).to_numpy()
    out = {"dates": days}
    for c in ("open", "high", "low", "close", "volume"):
        m = np.full((len(days), len(slots)), np.nan)
        m[di, si] = bars[c].to_numpy(dtype=float)
        out[c] = m
    fin = np.isfinite(out["close"])
    out["n_bars"] = fin.sum(axis=1)
    out["last_col"] = len(slots) - 1 - fin[:, ::-1].argmax(axis=1)    # last bar that traded
    return out


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Column of the first True in each row, or -1."""
    has = mask.any(axis=1)
    return np.where(has, mask.argmax(axis=1), -1)


def simulate(m: dict, or_bars: int, reward_risk: float, cost: float, side_override: np.ndarray | None = None,
             entry_override: np.ndarray | None = None) -> pd.DataFrame:
    """Every breakout trade for one stock, before any filter. One row per day that has a breakout.

    side_override / entry_override let the coin-flip baseline reuse the same entry bar with a chosen side.
    """
    H, L, C = m["high"], m["low"], m["close"]
    n_days, n_slots = C.shape
    orh = np.nanmax(H[:, :or_bars], axis=1)
    orl = np.nanmin(L[:, :or_bars], axis=1)
    or_close = C[:, or_bars - 1]
    after_c = C[:, or_bars:]
    with np.errstate(invalid="ignore"):
        up = after_c > orh[:, None]
        dn = after_c < orl[:, None]
    j = _first_true(up | dn)
    ok = (j >= 0) & np.isfinite(orh) & np.isfinite(orl) & np.isfinite(or_close)
    rows = np.flatnonzero(ok)
    e_col = j[rows] + or_bars                        # entry bar column
    c_entry = C[rows, e_col]
    side = np.where(up[rows, j[rows]], 1, -1)
    stop_lvl = np.where(side == 1, orl[rows], orh[rows])
    if side_override is not None:                    # same entry bar, same stop distance, chosen side
        dist = np.abs(c_entry - stop_lvl)
        side = side_override
        stop_lvl = c_entry - side * dist
    entry = c_entry * (1 + side * cost)
    risk = np.abs(entry - stop_lvl)
    target = entry + side * reward_risk * risk

    cols = np.arange(n_slots)[None, :]
    later = cols > e_col[:, None]
    Hs, Ls = H[rows], L[rows]
    with np.errstate(invalid="ignore"):
        hit_stop = later & np.where(side[:, None] == 1, Ls <= stop_lvl[:, None], Hs >= stop_lvl[:, None])
        hit_tgt = later & np.where(side[:, None] == 1, Hs >= target[:, None], Ls <= target[:, None])
    ps, pt = _first_true(hit_stop), _first_true(hit_tgt)
    big = n_slots + 1
    ps_ = np.where(ps < 0, big, ps)
    pt_ = np.where(pt < 0, big, pt)
    last_col = m["last_col"][rows]
    stop_first = (ps_ <= pt_) & (ps_ < big)
    tgt_first = (pt_ < ps_)
    how = np.where(stop_first, "stop", np.where(tgt_first, "target", "close"))
    level = np.where(stop_first, stop_lvl, np.where(tgt_first, target, C[rows, last_col]))
    exit_px = level * (1 - side * cost)
    exit_col = np.where(stop_first, ps_, np.where(tgt_first, pt_, last_col))
    gap_through = np.zeros(len(rows), dtype=bool)    # stop bar opened beyond the stop: a real fill would be worse
    sf = np.flatnonzero(stop_first)
    o_at = m["open"][rows[sf], exit_col[sf]]
    gap_through[sf] = np.where(side[sf] == 1, o_at < stop_lvl[sf], o_at > stop_lvl[sf])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = side * (exit_px - entry) / risk
    return pd.DataFrame({
        "date": m["dates"][rows], "side": side, "entry_col": e_col, "exit_col": exit_col, "c_entry": c_entry,
        "entry": entry, "stop": stop_lvl, "target": target, "exit": exit_px, "how": how, "R": r,
        "risk_frac": risk / entry, "gap_through": gap_through,
        "or_high": orh[rows], "or_low": orl[rows], "or_close": or_close[rows],
        "or_volume": np.nansum(m["volume"][rows, :or_bars], axis=1), "day_volume": np.nansum(m["volume"][rows], axis=1),
        "n_bars": m["n_bars"][rows],
    })


def or_volume_ratio(m: dict, or_bars: int, lookback: int) -> pd.Series:
    """Opening-range volume over its average on the prior `lookback` sessions (known at the end of the range)."""
    v = pd.Series(np.nansum(m["volume"][:, :or_bars], axis=1), index=m["dates"])
    return v / v.rolling(lookback).mean().shift(1)


def apply_filters(tr: pd.DataFrame, feat: pd.DataFrame, s: dict, rvol: pd.Series | None, on: bool = True,
                  min_bars: int = 10) -> pd.DataFrame:
    """Keep the trades whose day passes the first version's tradeability filters.

    feat must hold `atr` and `adv` for each date (same-day or prior-day, as the caller chooses). With rvol=None the
    volume test is the first version's (the whole day's volume against the 20-day average); otherwise it is rvol.
    """
    f = feat.reindex(tr["date"])
    keep = (tr["n_bars"].to_numpy() >= min_bars) & f["atr"].notna().to_numpy() & f["adv"].notna().to_numpy()
    if on:
        rng = (tr["or_high"] - tr["or_low"]).to_numpy()
        keep &= rng >= tr["or_close"].to_numpy() * s["or_min_pct"]
        keep &= rng <= s["or_max_atr"] * f["atr"].to_numpy()
        if rvol is None:
            keep &= tr["day_volume"].to_numpy() >= s["rvol_min"] * f["adv"].to_numpy()
        else:
            keep &= (rvol.reindex(tr["date"]).to_numpy() >= s["rvol_min"])
    return tr[keep].copy()


def sequential_equity(r: pd.Series, start: float, risk_fraction: float) -> pd.DataFrame:
    """My first version's sizing: risk a fixed share of current equity on each trade, one trade after another."""
    eq, pnl, curve = start, [], []
    for x in r:
        p = x * eq * risk_fraction
        eq += p
        pnl.append(p)
        curve.append(eq)
    return pd.DataFrame({"PnL": pnl, "Equity": curve}, index=r.index)


def daily_returns(trades: pd.DataFrame, dates, risk_fraction: float, cap: float | None = None) -> pd.Series:
    """Daily portfolio return when every trade of a day risks `risk_fraction` of that morning's equity.

    With a cap, a trade whose notional would exceed `cap` x equity is scaled down to that notional.
    """
    w = pd.Series(1.0, index=trades.index)
    if cap is not None:
        notional = risk_fraction / trades["risk_frac"]
        w = np.minimum(1.0, cap / notional)
    ret = (trades["R"] * risk_fraction * w).groupby(trades["date"]).sum()
    return ret.reindex(pd.Index(dates), fill_value=0.0)
