"""The morning watchlist: daily features per stock and the screener that ranks them.

Three numbers describe a stock on a given day, all from daily bars:
* price: the raw close (what a trader saw on the screen, before any later split adjustment),
* dollar volume: the 20-day average share volume times the close, in $ millions,
* ATR %: the 14-day average true range over the close, in percent.

`same_day=True` gives the numbers as of that day's close, which is what my first version used on the day it traded.
`same_day=False` shifts them by one session, so a 09:45 decision only sees data through the previous close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(d: pd.DataFrame) -> pd.Series:
    prev = d["close"].shift()
    return pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)


def features(split: pd.DataFrame, raw: pd.DataFrame, s: dict, same_day: bool = True) -> pd.DataFrame:
    """Daily screener inputs for one stock, indexed by date."""
    atr = true_range(split).rolling(s["atr_days"]).mean()
    adv = split["volume"].rolling(s["dollar_volume_days"]).mean()
    out = pd.DataFrame({
        "price": raw["close"].reindex(split.index),
        "dollar_volume_musd": adv * split["close"] / 1e6,
        "atr_pct": atr / split["close"] * 100,
        "atr": atr,                 # in split-adjusted dollars, the same units as the 15-minute bars
        "adv": adv,                 # in split-adjusted shares
        "n_days": np.arange(1, len(split) + 1),
    }, index=split.index)
    return out if same_day else out.shift(1)


def screen(day_rows: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Rank one day's candidates. day_rows has one row per stock with price, dollar_volume_musd and atr_pct.

    Hard filters first (price band, dollar volume floor, ATR floor), then a score that is half the percentile rank of
    dollar volume and half the percentile rank of ATR % among the stocks that passed. The top `watchlist_size` stocks
    are the watchlist.
    """
    rows = day_rows.dropna(subset=["price", "dollar_volume_musd", "atr_pct"]).copy()
    rows["pass_price"] = rows["price"].between(s["price_min"], s["price_max"])
    rows["pass_volume"] = rows["dollar_volume_musd"] > s["dollar_volume_min_musd"]
    rows["pass_atr"] = rows["atr_pct"] > s["atr_pct_min"]
    rows["passed"] = rows["pass_price"] & rows["pass_volume"] & rows["pass_atr"]
    p = rows[rows["passed"]]
    w = s["weights"]
    rows["score"] = np.nan
    rows.loc[p.index, "score"] = (p["dollar_volume_musd"].rank(pct=True) * w["dollar_volume"]
                                  + p["atr_pct"].rank(pct=True) * w["atr_pct"])
    rows = rows.sort_values(["score"], ascending=False, na_position="last")
    rows["watchlist"] = False
    rows.loc[rows.index[: min(s["watchlist_size"], int(rows["passed"].sum()))], "watchlist"] = True
    return rows


def daily_watchlists(feats: dict[str, pd.DataFrame], s: dict, dates, min_days: int = 1) -> dict:
    """Watchlist for every date: {date: [tickers]} using each stock's feature row on that date."""
    panel = pd.concat({k: v for k, v in feats.items()}, names=["ticker", "date"])
    out = {}
    by_date = {d: g.droplevel("date") for d, g in panel.groupby(level="date")}
    for d in dates:
        g = by_date.get(d)
        if g is None:
            out[d] = []
            continue
        g = g[g["n_days"] >= min_days]
        r = screen(g, s)
        out[d] = list(r.index[r["watchlist"]])
    return out
