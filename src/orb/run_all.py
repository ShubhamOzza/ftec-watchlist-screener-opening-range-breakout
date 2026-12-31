"""Run every step and write reports/results.json, the CSV tables and the figures.

Usage (from the project root, with the data/ cache filled by `python -m orb.data`):
    PYTHONPATH=src python -m orb.run_all
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, vizstyle
from .backtest import apply_filters, daily_returns, day_matrix, or_volume_ratio, sequential_equity, simulate
from .config import load_config, load_targets, path
from .metrics import (cluster_bootstrap_diff, cluster_bootstrap_mean, deflated_sharpe, equity_stats, trade_stats)
from .screener import daily_watchlists, features, screen

SLOTS = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 15, 30, 45) if (h, m) >= (9, 30)]


def _f(x):
    """JSON-safe float."""
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return _f(float(o))
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


PCT = {"Win rate", "Return", "Max drawdown", "Return on $100,000"}
TWO = {"Sharpe"}


def _cell(col, v):
    if isinstance(v, (bool, np.bool_)) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if col in PCT:
        return f"{100 * float(v):.1f}%"
    if col in {"Target (R)", "Cost per side (bps)", "Opening range (min)"}:
        return f"{float(v):g}"
    if col in TWO:
        return f"{float(v):.2f}"
    if float(v).is_integer() and abs(v) >= 1:
        return f"{float(v):g}"
    return f"{float(v):.3f}"


def as_table(records: list[dict]) -> dict:
    """{columns, rows} with every number formatted for the documents (percent columns as %)."""
    cols = list(records[0].keys()) if records else []
    rows = []
    for r in records:
        rows.append({c: _cell(r.get("Measure") if c != "Measure" and r.get("Measure") in PCT else c, r[c])
                     for c in cols})
    return {"columns": cols, "rows": rows}


class Book:
    """All per-stock inputs, built once."""

    def __init__(self, cfg):
        self.cfg = cfg
        fv = cfg["first_version"]
        self.s = {**fv["screener"], **fv["strategy"]}
        self.syms = list(fv["candidates"])
        self.cal = data.calendar(cfg)
        self.dsplit = data.daily(cfg, "split")
        self.draw = data.daily(cfg, "raw")
        self.mats = {k: day_matrix(data.intraday(cfg, k, self.cal), SLOTS) for k in self.syms}
        self.same = {k: features(self.dsplit[k], self.draw[k], fv["screener"], True) for k in self.syms}
        self.prior = {k: features(self.dsplit[k], self.draw[k], fv["screener"], False) for k in self.syms}
        self.lookback = fv["screener"]["dollar_volume_days"]

    def trades(self, sym, or_bars=1, rr=None, cost=None, filters=True, same_day=False, day_volume=False,
               sides=False):
        """Filtered ORB trades of one stock. same_day/day_volume switch on the first version's look-ahead inputs."""
        s = self.s
        rr = s["reward_risk"] if rr is None else rr
        cost = s["cost_per_side"] if cost is None else cost
        m = self.mats[sym]
        tr = simulate(m, or_bars, rr, cost)
        if sides:                                    # the same entries with the side forced long, then short
            tr["R_long"] = simulate(m, or_bars, rr, cost, side_override=np.ones(len(tr), int))["R"].to_numpy()
            tr["R_short"] = simulate(m, or_bars, rr, cost, side_override=-np.ones(len(tr), int))["R"].to_numpy()
        feat = (self.same if same_day else self.prior)[sym]
        rvol = None if day_volume else or_volume_ratio(m, or_bars, self.lookback)
        out = apply_filters(tr, feat, s, rvol, on=filters, min_bars=s["min_bars"])
        out.insert(0, "ticker", sym)
        out["ret"] = out["side"] * (out["exit"] - out["entry"]) / out["entry"]
        return out

    def all_trades(self, **kw):
        t = pd.concat([self.trades(k, **kw) for k in self.syms], ignore_index=True)
        return t.sort_values(["date", "ticker"]).reset_index(drop=True)


def on_list(t: pd.DataFrame, wl: dict) -> pd.Series:
    return pd.Series([tk in wl.get(d, ()) for tk, d in zip(t["ticker"], t["date"])], index=t.index)


def main() -> None:
    cfg, tg = load_config(), load_targets()
    fv, ext = cfg["first_version"], cfg["extension"]
    s = {**fv["screener"], **fv["strategy"]}
    vizstyle.apply()
    b = Book(cfg)
    res: dict = {"tables": {}}
    sessions = list(b.cal["date"])

    # ---------------- data profile ----------------
    prof = data.profile(cfg, b.cal)["symbols"]
    pdf = pd.DataFrame(prof)
    res["data"] = {"n_symbols": len(pdf), "n_bars": int(pdf["bars"].sum()), "first_day": min(pdf["first_day"]),
                   "last_day": str(max(max(m["dates"]) for m in b.mats.values())),
                   "n_late_listings": int((pdf["first_day"] > str(cfg["data"]["start"])).sum()),
                   "late_listings": pdf.loc[pdf["first_day"] > "2016-02-01", "symbol"].tolist(),
                   "zero_volume_bars": int(pdf["zero_volume_bars"].sum()), "bad_hilo": int(pdf["bad_hilo"].sum()),
                   "short_sessions_median": float(pdf["short_sessions"].median()),
                   "meta": json.loads((data.DATA / "download.json").read_text(encoding="utf-8"))}
    pdf.to_csv(path("reports/data_profile.csv"), index=False)
    res["tables"]["profile"] = pdf.rename(columns={"symbol": "Stock", "first_day": "First session",
                                                   "sessions": "Sessions", "zero_volume_bars": "Zero-volume bars",
                                                   "bad_hilo": "Broken high/low"})[
        ["Stock", "First session", "Sessions", "Zero-volume bars", "Broken high/low"]].to_dict("records")

    # ---------------- 1. reproduce the first version ----------------
    run = pd.Timestamp(str(fv["run_date"])).date()
    upto = [d for d in sessions if d <= run]
    window = upto[-fv["intraday_sessions"]:]
    fvt = data.first_version_trades()
    tf = tg["first_version"]

    # the sizing: PnL and Equity columns follow from the saved R column
    seq = sequential_equity(fvt["R"], s["equity_start"], s["risk_fraction"])
    size_gap = float((seq["Equity"] - fvt["Equity"]).abs().max())

    # c2: the screener as of the run date
    day = pd.DataFrame({k: b.same[k].loc[run] for k in b.syms if run in b.same[k].index}).T
    scr = screen(day, s)
    wl_run = sorted(scr.index[scr["watchlist"]])
    c2 = wl_run == sorted(tf["tickers"])
    scr_tab = scr.reset_index().rename(columns={"index": "ticker"})
    scr_tab.to_csv(path("reports/screener_run_date.csv"), index=False)

    # c1: the first version's rules on Alpaca bars, its eight stocks, its window
    fixed = sorted(tf["tickers"])
    orig = pd.concat([b.trades(k, same_day=True, day_volume=True) for k in fixed])
    orig = orig[orig["date"].isin(window)].sort_values(["date", "ticker"]).reset_index(drop=True)
    key = lambda t, tk, d, sd: list(zip(t[tk], t[d], t[sd]))
    mine = orig.assign(Side=np.where(orig["side"] == 1, "Long", "Short"))
    mk = pd.DataFrame({"ticker": mine["ticker"], "Date": mine["date"], "Side": mine["Side"], "R_mine": mine["R"]})
    both = fvt.rename(columns={"Ticker": "ticker"}).merge(mk, on=["ticker", "Date", "Side"], how="left")
    found = int(both["R_mine"].notna().sum())
    matched = both.dropna(subset=["R_mine"])
    only_mine = len(mk) - found
    seq_mine = sequential_equity(orig["R"], s["equity_start"], s["risk_fraction"])
    res["reproduce"] = {
        "window_start": str(window[0]), "window_end": str(window[-1]), "window_sessions": len(window),
        "size_gap_usd": size_gap, "screener_same": bool(c2), "watchlist_alpaca": wl_run,
        "watchlist_first": fixed, "screener_missing": sorted(set(fixed) - set(wl_run)),
        "screener_extra": sorted(set(wl_run) - set(fixed)),
        "n_first": tf["n_trades"], "n_mine": int(len(orig)), "n_found": found, "share_found": found / tf["n_trades"],
        "n_only_mine": int(only_mine),
        "r_corr": float(np.corrcoef(matched["R"], matched["R_mine"])[0, 1]) if found > 2 else None,
        "r_mad": float((matched["R"] - matched["R_mine"]).abs().median()) if found else None,
        "mine_total_return": float(seq_mine["Equity"].iloc[-1] / s["equity_start"] - 1) if len(orig) else None,
        "mine_mean_R": float(orig["R"].mean()), "mine_win_rate": float((orig["R"] > 0).mean()),
    }
    # the trades the filtered rerun misses: are they in the engine before filters, and why are they filtered out?
    raw_rows = []
    for k in fixed:
        tr = simulate(b.mats[k], 1, s["reward_risk"], s["cost_per_side"])
        tr = tr[tr["date"].isin(window)]
        f = b.same[k].reindex(tr["date"])
        raw_rows.append(pd.DataFrame({"ticker": k, "Date": tr["date"].to_numpy(),
                                      "Side": np.where(tr["side"] == 1, "Long", "Short"), "R_engine": tr["R"].to_numpy(),
                                      "rvol_day": tr["day_volume"].to_numpy() / f["adv"].to_numpy()}))
    raw = pd.concat(raw_rows)
    both = both.merge(raw, on=["ticker", "Date", "Side"], how="left")
    miss = both[both["R_mine"].isna()]
    res["reproduce"].update({
        "n_engine_found": int(both["R_engine"].notna().sum()),
        "r_corr_engine": float(np.corrcoef(both.dropna(subset=["R_engine"])["R"],
                                           both.dropna(subset=["R_engine"])["R_engine"])[0, 1]),
        "n_missing": int(len(miss)), "missing_rvol_min": float(miss["rvol_day"].min()) if len(miss) else None,
        "missing_rvol_max": float(miss["rvol_day"].max()) if len(miss) else None,
        "missing_all_volume_filter": bool(len(miss) and (miss["rvol_day"] < s["rvol_min"]).all()),
    })
    # Alpaca's daily volume against the sum of its own regular-session bars (extended hours are the difference)
    ratios = []
    for k in fixed:
        m = b.mats[k]
        sess = pd.Series(np.nansum(m["volume"], axis=1), index=m["dates"])
        dv = b.dsplit[k]["volume"].reindex(sess.index)
        ratios.append((dv / sess)[[d in set(window) for d in sess.index]])
    res["reproduce"]["daily_over_session_volume"] = float(pd.concat(ratios).median())
    both.to_csv(path("reports/first_version_vs_rerun.csv"), index=False)

    # ---------------- 2. look-ahead ladder on the same window ----------------
    wl_pit = daily_watchlists(b.prior, s, sessions, min_days=ext["min_history_days"])
    variants = {
        "first version (all three look-ahead inputs)": dict(same_day=True, day_volume=True, pit=False),
        "fix L1 only (opening-bar volume)": dict(same_day=True, day_volume=False, pit=False),
        "fix L2 only (prior-day ATR and volume)": dict(same_day=False, day_volume=True, pit=False),
        "fix L3 only (watchlist each morning)": dict(same_day=True, day_volume=True, pit=True),
        "all three fixed (point in time)": dict(same_day=False, day_volume=False, pit=True),
    }
    ladder = []
    for name, v in variants.items():
        if v["pit"]:
            t = b.all_trades(same_day=v["same_day"], day_volume=v["day_volume"])
            t = t[on_list(t, wl_pit)]
        else:
            t = pd.concat([b.trades(k, same_day=v["same_day"], day_volume=v["day_volume"]) for k in fixed])
        t = t[t["date"].isin(window)].sort_values(["date", "ticker"])
        eq = sequential_equity(t["R"], s["equity_start"], s["risk_fraction"])
        st = trade_stats(t["R"])
        ladder.append({"Variant": name, "Trades": st["n"], "Win rate": st["win_rate"], "Mean R": st["mean_R"],
                       "Return": float(eq["Equity"].iloc[-1] / s["equity_start"] - 1) if len(t) else 0.0,
                       "Stocks": int(t["ticker"].nunique())})
    lad = pd.DataFrame(ladder)
    c3 = bool(lad["Mean R"].iloc[-1] < lad["Mean R"].iloc[0])
    res["ladder"] = {"first_mean_R": lad["Mean R"].iloc[0], "pit_mean_R": lad["Mean R"].iloc[-1],
                     "first_return": lad["Return"].iloc[0], "pit_return": lad["Return"].iloc[-1],
                     "pit_trades": int(lad["Trades"].iloc[-1]), "pit_stocks": int(lad["Stocks"].iloc[-1]),
                     "l3_mean_R": lad["Mean R"].iloc[3], "l1_mean_R": lad["Mean R"].iloc[1],
                     "l2_mean_R": lad["Mean R"].iloc[2]}
    wl_window = {d: wl_pit.get(d, []) for d in window}
    res["ladder"]["window_list_names"] = sorted({k for v in wl_window.values() for k in v})
    res["tables"]["ladder"] = lad.to_dict("records")

    # ---------------- 3. the long sample, point in time ----------------
    ls = ext["long_sample"]
    lo, hi = pd.Timestamp(str(ls["start"])).date(), pd.Timestamp(str(ls["end"])).date()
    days = [d for d in sessions if lo <= d <= hi]
    allt = b.all_trades(sides=True)
    allt = allt[allt["date"].isin(days)].reset_index(drop=True)
    elig = pd.Series([b.prior[k].loc[d, "n_days"] >= ext["min_history_days"] if d in b.prior[k].index else False
                      for k, d in zip(allt["ticker"], allt["date"])], index=allt.index)
    allt = allt[elig.fillna(False).astype(bool)].reset_index(drop=True)
    allt["on_list"] = on_list(allt, wl_pit)
    base = allt[allt["on_list"]].reset_index(drop=True)
    off = allt[~allt["on_list"]].reset_index(drop=True)
    base.to_csv(path("reports/trades_point_in_time.csv"), index=False)
    bs = ext["bootstrap"]
    st = trade_stats(base["R"])
    ci = cluster_bootstrap_mean(base["R"], base["date"], bs["draws"], bs["seed"])
    c4 = bool(st["mean_R"] > 0 and ci[0] > 0)
    rf = s["risk_fraction"]
    d_unc = daily_returns(base, days, rf)
    d_cap = daily_returns(base, days, rf, cap=ext["leverage"]["notional_cap"])
    notional = rf / base["risk_frac"]
    spy = b.dsplit[ext["benchmark"]]["close"].pct_change().reindex(days).fillna(0.0)
    pd.DataFrame({"orb": d_unc, "orb_capped": d_cap, "spy": spy}).to_csv(path("reports/daily_returns.csv"))
    res["long"] = {
        "start": str(days[0]), "end": str(days[-1]), "sessions": len(days), **{f"t_{k}": v for k, v in st.items()},
        "ci_lo": ci[0], "ci_hi": ci[1], "n_days_with_trade": int(base["date"].nunique()),
        "mean_ret": float(base["ret"].mean()), "stocks_ever_listed": int(base["ticker"].nunique()),
        "share_long": float((base["side"] == 1).mean()),
        "share_stop": float((base["how"] == "stop").mean()), "share_target": float((base["how"] == "target").mean()),
        "share_close": float((base["how"] == "close").mean()),
        "gap_through_share_of_stops": float(base.loc[base["how"] == "stop", "gap_through"].mean()),
        "notional_median": float(notional.median()), "notional_over_1": float((notional > 1).mean()),
        "notional_over_cap": float((notional > ext["leverage"]["notional_cap"]).mean()),
        "uncapped": equity_stats(d_unc, ext["sharpe"]["periods_per_year"]),
        "capped": equity_stats(d_cap, ext["sharpe"]["periods_per_year"]),
        "spy": equity_stats(spy, ext["sharpe"]["periods_per_year"]),
    }
    # periods and years
    per_rows = []
    for pname, p in ext["periods"].items():
        a, z = pd.Timestamp(str(p["start"])).date(), pd.Timestamp(str(p["end"])).date()
        t = base[(base["date"] >= a) & (base["date"] <= z)]
        dd = [d for d in days if a <= d <= z]
        e = equity_stats(daily_returns(t, dd, rf), 252)
        c = cluster_bootstrap_mean(t["R"], t["date"], bs["draws"], bs["seed"])
        ts = trade_stats(t["R"])
        res["long"][f"{pname}_mean_R"], res["long"][f"{pname}_ci_lo"], res["long"][f"{pname}_ci_hi"] = \
            ts["mean_R"], c[0], c[1]
        res["long"][f"{pname}_n"], res["long"][f"{pname}_sharpe"] = ts["n"], e["sharpe"]
        per_rows.append({"Period": f"{pname} ({dd[0]} to {dd[-1]})", "Trades": ts["n"], "Win rate": ts["win_rate"],
                         "Mean R": ts["mean_R"], "95% CI low": c[0], "95% CI high": c[1],
                         "Return": e["total_return"], "Sharpe": e["sharpe"], "Max drawdown": e["max_drawdown"]})
    res["tables"]["periods"] = pd.DataFrame(per_rows).to_dict("records")
    base["year"] = [d.year for d in base["date"]]
    off["year"] = [d.year for d in off["date"]]
    yr = pd.DataFrame({"watchlist": base.groupby("year")["R"].mean(), "off_list": off.groupby("year")["R"].mean(),
                       "trades": base.groupby("year").size()})
    res["long"]["years_positive"] = int((yr["watchlist"] > 0).sum())
    res["long"]["n_years"] = int(len(yr))
    yr.to_csv(path("reports/mean_R_by_year.csv"))

    # error analysis: by side, by exit and by stock
    res["long"]["mean_R_long"] = float(base.loc[base["side"] == 1, "R"].mean())
    res["long"]["mean_R_short"] = float(base.loc[base["side"] == -1, "R"].mean())
    by_tk = base.groupby("ticker")["R"].agg(["count", "mean"]).sort_values("mean")
    by_tk.to_csv(path("reports/mean_R_by_stock.csv"))
    res["long"]["best_stock"], res["long"]["best_stock_R"] = by_tk.index[-1], float(by_tk["mean"].iloc[-1])
    res["long"]["worst_stock"], res["long"]["worst_stock_R"] = by_tk.index[0], float(by_tk["mean"].iloc[0])
    res["long"]["stocks_positive"] = int((by_tk["mean"] > 0).sum())
    res["long"]["stocks_traded"] = int(len(by_tk))
    hour = base.assign(h=[SLOTS[c][:2] for c in base["entry_col"]]).groupby("h")["R"].agg(["count", "mean"])
    hour.to_csv(path("reports/mean_R_by_entry_hour.csv"))
    for how in ("stop", "target", "close"):
        res["long"][f"mean_R_{how}"] = float(base.loc[base["how"] == how, "R"].mean())
    first_bar = base["entry_col"] == 1                    # entry on the 09:45 bar's close, the first possible
    res["long"]["n_entry_first"], res["long"]["mean_R_entry_first"] = int(first_bar.sum()), float(base.loc[first_bar, "R"].mean())
    res["long"]["n_entry_later"], res["long"]["mean_R_entry_later"] = int((~first_bar).sum()), float(base.loc[~first_bar, "R"].mean())
    res["long"]["share_entry_first"] = float(first_bar.mean())
    res["prose"] = {"breakeven_win_rate": 1 / (1 + s["reward_risk"]), "n_claims": len(cfg["claims"]),
                    "first_window_sessions": fv["intraday_sessions"]}
    res["prose"]["late_listings"] = ", ".join(res["data"]["late_listings"])

    # costs
    cost_rows = []
    for c in ext["costs_per_side"]:
        t = b.all_trades(cost=c)
        t = t[t["date"].isin(days)]
        t = t[on_list(t, wl_pit)]
        e = equity_stats(daily_returns(t, days, rf), 252)
        cost_rows.append({"Cost per side (bps)": c * 1e4, "Trades": len(t), "Mean R": t["R"].mean(),
                          "Mean return per trade (%)": t["ret"].mean() * 100, "Return": e["total_return"],
                          "Sharpe": e["sharpe"]})
    # break-even cost: the gross mean return per trade, split over two sides
    gross = b.all_trades(cost=0.0)
    gross = gross[gross["date"].isin(days)]
    gross = gross[on_list(gross, wl_pit)]
    res["long"]["gross_mean_R"] = float(gross["R"].mean())
    res["long"]["gross_mean_ret_bps"] = float(gross["ret"].mean() * 1e4)
    res["long"]["breakeven_cost_bps_per_side"] = float(gross["ret"].mean() * 1e4 / 2)
    res["tables"]["costs"] = pd.DataFrame(cost_rows).to_dict("records")
    res["long"]["return_by_cost"] = {f"bps{int(round(r['Cost per side (bps)']))}": r["Return"] for r in cost_rows}

    # ---------------- c5: coin-flip side ----------------
    rd = ext["random_direction"]
    rng = np.random.default_rng(rd["seed"])
    RL, RS = base["R_long"].to_numpy(), base["R_short"].to_numpy()
    flips = rng.integers(0, 2, size=(rd["draws"], len(base))).astype(bool)
    rand_means = np.where(flips, RL[None, :], RS[None, :]).mean(axis=1)
    p95 = float(np.quantile(rand_means, 0.95))
    c5 = bool(st["mean_R"] > p95)
    res["random"] = {"p05": float(np.quantile(rand_means, 0.05)), "p50": float(np.median(rand_means)), "p95": p95,
                     "share_above_actual": float((rand_means >= st["mean_R"]).mean()),
                     "mean_R_all_long": float(RL.mean()), "mean_R_all_short": float(RS.mean())}

    # ---------------- c6: watchlist against the stocks left off ----------------
    st_off = trade_stats(off["R"])
    dci = cluster_bootstrap_diff(base, off, bs["draws"], bs["seed"])
    c6 = bool(st["mean_R"] > st_off["mean_R"] and dci[0] > 0)
    res["screener_value"] = {"off_n": st_off["n"], "off_mean_R": st_off["mean_R"], "diff": st["mean_R"] - st_off["mean_R"],
                             "diff_lo": dci[0], "diff_hi": dci[1], "off_win_rate": st_off["win_rate"],
                             "years_list_beats_off": int((yr["watchlist"] > yr["off_list"]).sum())}

    # ---------------- c7: the 24-variant grid and the deflated Sharpe ratio ----------------
    g = ext["grid"]
    grid_rows, daily_by = [], {}
    for om in g["or_minutes"]:
        for rr in g["reward_risk"]:
            for fl_raw in g["filters"]:
                fl = "on" if fl_raw in (True, "on") else "off"     # YAML 1.1 reads on/off as booleans
                t = b.all_trades(or_bars=om // s["bar_minutes"], rr=rr, filters=(fl == "on"))
                t = t[t["date"].isin(days)]
                t = t[on_list(t, wl_pit)]
                dr = daily_returns(t, days, rf)
                e = equity_stats(dr, 252)
                daily_by[(om, rr, fl)] = dr
                grid_rows.append({"Opening range (min)": om, "Target (R)": rr, "Filters": fl, "Trades": len(t),
                                  "Mean R": t["R"].mean(), "Sharpe": e["sharpe"], "Return": e["total_return"]})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(path("reports/grid.csv"), index=False)
    trial_sr = np.array([d.mean() / d.std(ddof=1) for d in daily_by.values()])
    base_key = (fv["strategy"]["bar_minutes"], s["reward_risk"], "on")
    dsr = deflated_sharpe(daily_by[base_key], trial_sr)
    best = grid.loc[grid["Sharpe"].idxmax()]
    dsr_best = deflated_sharpe(daily_by[(int(best["Opening range (min)"]), float(best["Target (R)"]),
                                         best["Filters"])], trial_sr)
    c7 = bool(dsr["dsr"] > ext["deflated_sharpe"]["threshold"])
    res["grid"] = {"base": dsr, "best": dsr_best, "best_or": int(best["Opening range (min)"]),
                   "best_rr": float(best["Target (R)"]), "best_filters": best["Filters"],
                   "best_sharpe": float(best["Sharpe"]), "best_mean_R": float(best["Mean R"]),
                   "n_positive_mean_R": int((grid["Mean R"] > 0).sum()), "n_variants": int(len(grid)),
                   "n_positive_sharpe": int((grid["Sharpe"] > 0).sum()),
                   "sharpe_min": float(grid["Sharpe"].min()), "sharpe_max": float(grid["Sharpe"].max())}
    res["tables"]["grid"] = grid.to_dict("records")

    # ---------------- c8: the first version's window among all 60-session windows ----------------
    w = ext["rolling_window_sessions"]
    roll = (1 + d_unc).rolling(w).apply(np.prod, raw=True).dropna() - 1
    pct = float((roll < tf["total_return"]).mean())
    c8 = bool(pct > 0.90)
    res["rolling"] = {"n_windows": int(len(roll)), "percentile_first": pct, "p50": float(roll.median()),
                      "p90": float(roll.quantile(0.9)), "max": float(roll.max()), "min": float(roll.min()),
                      "share_positive": float((roll > 0).mean()),
                      "pit_window_return": float(roll.get(window[-1], np.nan))}

    res["prose"]["watchlist"] = ", ".join(res["reproduce"]["watchlist_alpaca"])
    res["prose"]["window_extra_names"] = ", ".join(sorted(set(res["ladder"]["window_list_names"]) - set(fixed)))
    res["prose"]["first_window_share_above"] = 1 - pct

    # ---------------- claims ----------------
    claims = {"c1": res["reproduce"]["share_found"] >= 0.80, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6,
              "c7": c7, "c8": c8}
    res["claims"] = {k: bool(v) for k, v in claims.items()}
    res["n_claims_hold"] = int(sum(claims.values()))
    res["tables"]["claims"] = [{"Claim": k, "Statement": cfg["claims"][k], "Result": "holds" if v else "fails"}
                               for k, v in claims.items()]
    res["tables"]["first_vs_rerun"] = [
        {"Measure": "Trades", "First version (Yahoo)": tf["n_trades"], "Rerun (Alpaca)": len(orig)},
        {"Measure": "Win rate", "First version (Yahoo)": tf["win_rate"],
         "Rerun (Alpaca)": res["reproduce"]["mine_win_rate"]},
        {"Measure": "Mean R", "First version (Yahoo)": tf["mean_R"],
         "Rerun (Alpaca)": res["reproduce"]["mine_mean_R"]},
        {"Measure": "Return on $100,000", "First version (Yahoo)": tf["total_return"],
         "Rerun (Alpaca)": res["reproduce"]["mine_total_return"]},
    ]

    # ---------------- figures ----------------
    figures(b, res, scr, wl_run, orig, fvt, lad, d_unc, d_cap, spy, yr, rand_means, st, roll, tf, grid, days, window)
    import shutil
    path("docs/figures/x").parent.mkdir(parents=True, exist_ok=True)
    for f in path("figures/x").parent.glob("fig*.png"):
        shutil.copy2(f, path(f"docs/figures/{f.name}"))
    res["tables"] = {k: as_table(v) for k, v in res["tables"].items()}
    path("reports/results.json").write_text(json.dumps(_clean(res), indent=1), encoding="utf-8")
    print(json.dumps(_clean({k: res[k] for k in ("claims", "reproduce", "ladder")}), indent=1))
    print(json.dumps(_clean({k: v for k, v in res["long"].items() if not isinstance(v, dict)}), indent=1))


def figures(b, res, scr, wl_run, orig, fvt, lad, d_unc, d_cap, spy, yr, rand_means, st, roll, tf, grid, days,
            window):
    V = vizstyle
    # fig1: the screener on the run date
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    sc = scr.dropna(subset=["dollar_volume_musd", "atr_pct"])
    off = sc[~sc["watchlist"]]
    on = sc[sc["watchlist"]]
    ax.scatter(off["dollar_volume_musd"], off["atr_pct"], s=40, color=V.NEUTRAL, label="not picked",
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(on["dollar_volume_musd"], on["atr_pct"], s=60, color=V.SERIES[0], label="watchlist",
               edgecolor="white", linewidth=1.5, zorder=4)
    for tk, r in sc.iterrows():
        if not (r["watchlist"] or not r["passed"]):     # label the picks and the stocks a filter removed
            continue
        ax.annotate(tk, (r["dollar_volume_musd"], r["atr_pct"]), textcoords="offset points", xytext=(5, 3),
                    fontsize=7.5, color=V.INK if r["watchlist"] else V.INK_2)
    s = b.s
    ax.axvline(s["dollar_volume_min_musd"], color=V.INK_2, lw=1, ls="--")
    ax.axhline(s["atr_pct_min"], color=V.INK_2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("20-day average dollar volume ($ millions, log scale)")
    ax.set_ylabel("14-day ATR (% of price)")
    ax.set_title(f"The screener on {res['reproduce']['window_end']}: {len(sc)} candidates, dashed lines are the floors")
    ax.annotate("labelled: the watchlist and the stocks a filter removed", (0.99, -0.16), xycoords="axes fraction",
                ha="right", va="top", fontsize=7.5, color=V.INK_2)
    ax.legend(loc="upper right")
    fig.savefig(path("figures/fig1_screener.png"))
    plt.close(fig)

    # fig2: one trade drawn on its day
    pick = orig.sort_values(["how", "R"], ascending=[False, False])
    row = pick[pick["how"] == "target"].iloc[0] if (pick["how"] == "target").any() else pick.iloc[0]
    m = b.mats[row["ticker"]]
    i = int(np.flatnonzero(m["dates"] == row["date"])[0])
    x = np.arange(m["n_bars"][i])
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.vlines(x, m["low"][i, x], m["high"][i, x], color=V.NEUTRAL, lw=1.2)
    ax.plot(x, m["close"][i, x], color=V.SERIES[0], lw=2, label="15-minute close")
    ax.axhspan(row["or_low"], row["or_high"], color=V.BLUE_RAMP[0], alpha=0.35, lw=0, label="opening range (09:30 bar)")
    for lvl, name, col in ((row["stop"], "stop", V.CRITICAL), (row["target"], "target", V.SERIES[2])):
        ax.axhline(lvl, color=col, lw=1.2, ls="--")
        ax.annotate(name, (x[-1], lvl), textcoords="offset points", xytext=(4, 0), va="center", fontsize=8,
                    color=V.INK)
    ax.scatter([row["entry_col"]], [row["c_entry"]], s=70, color=V.SERIES[1], zorder=5, edgecolor="white",
               linewidth=2, label="entry")
    ax.scatter([row["exit_col"]], [row["exit"]], s=70, color=V.INK, zorder=5, edgecolor="white", linewidth=2,
               label="exit")
    ax.set_xticks(x[::2])
    ax.set_xticklabels([SLOTS[k] for k in x[::2]], rotation=0, fontsize=7.5)
    ax.set_ylabel("price ($, split-adjusted)")
    side = "long" if row["side"] == 1 else "short"
    ax.set_title(f"{row['ticker']} on {row['date']}: {side} breakout, exit at {row['how']}, R = {row['R']:.2f}")
    ax.legend(loc="best", fontsize=7.5)
    ax.set_xlim(-0.5, x[-1] + 2.5)
    fig.savefig(path("figures/fig2_example_trade.png"))
    plt.close(fig)
    res["example"] = {"ticker": row["ticker"], "date": str(row["date"]), "side": side, "R": float(row["R"]),
                      "or_high": float(row["or_high"]), "or_low": float(row["or_low"]), "entry": float(row["entry"]),
                      "stop": float(row["stop"]), "target": float(row["target"]), "exit": float(row["exit"]),
                      "entry_time": SLOTS[int(row["entry_col"])], "exit_time": SLOTS[int(row["exit_col"])]}

    # fig3: the look-ahead ladder
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    yy = np.arange(len(lad))[::-1]
    cols = [V.NEUTRAL] * (len(lad) - 1) + [V.SERIES[0]]
    cols[0] = V.SERIES[1]
    ax.barh(yy, lad["Mean R"], color=cols, height=0.6)
    for y_, (_, r) in zip(yy, lad.iterrows()):
        mr = r["Mean R"]
        ax.annotate(f"{mr:.2f} R, {r['Trades']} trades", (mr, y_), textcoords="offset points",
                    xytext=(4 if mr >= 0 else -4, 0), ha="left" if mr >= 0 else "right", va="center",
                    fontsize=8, color=V.INK)
    ax.set_yticks(yy)
    ax.set_yticklabels(lad["Variant"], fontsize=8)
    ax.axvline(0, color=V.INK_2, lw=0.8)
    lo_, hi_ = min(0, lad["Mean R"].min()), max(0, lad["Mean R"].max())
    ax.set_xlim(lo_ - 0.6 * (hi_ - lo_ + 0.1), hi_ + 0.45 * (hi_ - lo_ + 0.1))
    ax.set_xlabel("mean net R per trade")
    ax.set_title(f"Same 60 sessions ({window[0]} to {window[-1]}), Alpaca bars")
    fig.savefig(path("figures/fig3_lookahead.png"))
    plt.close(fig)

    # fig4: growth of $1, point in time, against SPY
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    idx = pd.to_datetime(pd.Index(days))
    for ser, name, col in ((d_unc, "ORB, 1% risk per trade", V.SERIES[0]),
                           (d_cap, "ORB, notional capped at 50% of equity", V.SERIES[2]),
                           (spy, "SPY (price only)", V.NEUTRAL)):
        eq = (1 + ser).cumprod().to_numpy()
        ax.plot(idx, eq, color=col, lw=1.4)
        ax.annotate(f"{name}: {eq[-1]:.2f}", (idx[-1], eq[-1]), textcoords="offset points", xytext=(4, 0),
                    va="center", fontsize=8, color=V.INK)
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 4])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1, color=V.INK_2, lw=0.8)
    ax.set_ylabel("growth of $1 (log scale)")
    ax.set_title("Point-in-time screener and ORB, 2016 to 2026, after 2 bps per side")
    ax.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=1150))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(idx[0].year + 1, idx[-1].year + 1, 2)])
    ax.set_xticklabels([str(y) for y in range(idx[0].year + 1, idx[-1].year + 1, 2)])
    fig.savefig(path("figures/fig4_equity.png"))
    plt.close(fig)

    # fig5: mean R by year, watchlist against the stocks left off
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    xx = np.arange(len(yr))
    ax.bar(xx - 0.2, yr["watchlist"], width=0.38, color=V.SERIES[0], label="on that morning's watchlist")
    ax.bar(xx + 0.2, yr["off_list"], width=0.38, color=V.NEUTRAL, label="candidates left off")
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(yr.index.astype(str))
    ax.set_ylabel("mean net R per trade")
    ax.set_title("Mean R by year, point-in-time rules")
    ax.legend(loc="lower left", ncol=2)
    fig.savefig(path("figures/fig5_by_year.png"))
    plt.close(fig)

    # fig6: coin-flip sides
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.hist(rand_means, bins=40, color=V.NEUTRAL, edgecolor="white")
    ax.axvline(st["mean_R"], color=V.SERIES[1], lw=2)
    ax.annotate(f"breakout side: {st['mean_R']:.3f} R", (st["mean_R"], ax.get_ylim()[1] * 0.9),
                textcoords="offset points", xytext=(5, 0), fontsize=8, color=V.INK)
    ax.set_xlabel("mean net R per trade, side chosen by coin flip (simulated, 1,000 draws)")
    ax.set_ylabel("draws")
    ax.set_title("Same entries and stop distances, random side")
    fig.savefig(path("figures/fig6_random_side.png"))
    plt.close(fig)

    # fig7: rolling 60-session returns
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.hist(roll * 100, bins=50, color=V.BLUE_RAMP[3], edgecolor="white")
    ax.axvline(tf["total_return"] * 100, color=V.SERIES[1], lw=2)
    ax.annotate(f"first version: {tf['total_return'] * 100:.1f}%", (tf["total_return"] * 100, ax.get_ylim()[1] * 0.9),
                textcoords="offset points", xytext=(-5, 0), ha="right", fontsize=8, color=V.INK)
    ax.set_xlabel("return over 60 sessions (%), point-in-time strategy, every window 2016 to 2026")
    ax.set_ylabel("windows")
    ax.set_title("Where a 60-session result of the first version's size sits")
    fig.savefig(path("figures/fig7_rolling60.png"))
    plt.close(fig)

    # fig8: the grid
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    vmax = float(np.nanmax(np.abs(grid["Sharpe"])))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [V.SERIES[1], "#f0f0f0", V.SERIES[0]])
    for ax, fl in zip(axes, ("on", "off")):
        gg = grid[grid["Filters"] == fl].pivot(index="Opening range (min)", columns="Target (R)", values="Sharpe")
        im = ax.imshow(gg.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for (yi, xi), v in np.ndenumerate(gg.to_numpy()):
            ax.text(xi, yi, f"{v:.2f}", ha="center", va="center", fontsize=8, color=V.INK)
        ax.set_xticks(range(gg.shape[1]))
        ax.set_xticklabels([f"{c:g}R" for c in gg.columns])
        ax.set_yticks(range(gg.shape[0]))
        ax.set_yticklabels([f"{r} min" for r in gg.index])
        ax.set_title(f"filters {fl}")
        ax.grid(False)
        ax.set_xlabel("profit target")
    axes[0].set_ylabel("opening range")
    fig.suptitle(f"Annualized Sharpe ratio of all {len(grid)} variants, 2016 to 2026", fontsize=11, y=1.04)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Sharpe")
    fig.savefig(path("figures/fig8_grid.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
