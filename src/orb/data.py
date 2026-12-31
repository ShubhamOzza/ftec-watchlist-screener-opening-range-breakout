"""Downloads, caching and data profiles.

Everything comes from Alpaca's market data API v2 (consolidated SIP feed) and is cached in data/, which is not in git
because the vendor does not allow redistribution. Each cache file has a JSON stamp with the retrieval time, so a rerun
uses the same numbers.

* 15-minute bars for every candidate stock, split-adjusted (prices and volumes on one basis across splits).
* Daily bars for every candidate plus SPY, split-adjusted (for ATR, volume and returns) and raw (for the price filter,
  which must use the price a trader saw that day).
* Alpaca's trading calendar, for the session open and close (early closes included).

Bars are labelled by their start time in New York time, so the 09:30 bar runs from 09:30 to 09:45.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd

from .config import ROOT

DATA = ROOT / "data"
COLS = ["open", "high", "low", "close", "volume"]


def _stamp(meta_path, info: dict) -> None:
    meta_path.write_text(json.dumps({**info, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                    indent=1), encoding="utf-8")


def _meta(meta_path) -> dict:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _headers(cfg: dict) -> dict:
    kid, sec = cfg["data"]["key_env"]
    if not os.environ.get(kid) or not os.environ.get(sec):
        raise RuntimeError(f"Set {kid} and {sec} to download Alpaca bars (or copy a cached data/ folder).")
    return {"APCA-API-KEY-ID": os.environ[kid], "APCA-API-SECRET-KEY": os.environ[sec]}


def _get(url: str, headers: dict, params: dict) -> dict:
    """One request with patient retries on rate limits and transient errors."""
    import requests
    for attempt in range(8):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=90)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"gave up on {url} {params.get('start')}")


def _symbols(cfg: dict) -> list[str]:
    return list(dict.fromkeys(cfg["first_version"]["candidates"]))


def calendar(cfg: dict) -> pd.DataFrame:
    """One row per trading day with the session open and close in New York time."""
    path, meta_path = DATA / "alpaca_calendar.csv", DATA / "alpaca_calendar.json"
    d = cfg["data"]
    if d.get("refresh") or not path.exists():
        start = (pd.Timestamp(str(d["start"])) - pd.Timedelta(days=60)).date()
        js = _get(d["calendar_url"], _headers(cfg), {"start": str(start), "end": str(d["end"])})
        DATA.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(js)[["date", "open", "close"]].to_csv(path, index=False)
        _stamp(meta_path, {"source": "Alpaca trading calendar, /v2/calendar"})
    cal = pd.read_csv(path)
    cal["date"] = pd.to_datetime(cal["date"]).dt.date
    return cal


def _download(cfg: dict, symbol: str, timeframe: str, adjustment: str, start, end) -> pd.DataFrame:
    d, headers, rows = cfg["data"], _headers(cfg), []
    params = {"timeframe": timeframe, "start": pd.Timestamp(str(start)).strftime("%Y-%m-%dT00:00:00Z"),
              "end": (pd.Timestamp(str(end)) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
              "feed": d["feed"], "adjustment": adjustment, "limit": 10000}
    while True:
        js = _get(d["bars_url"].format(symbol=symbol), headers, params)
        rows.extend(js.get("bars") or [])
        if not js.get("next_page_token"):
            break
        params["page_token"] = js["next_page_token"]
    if not rows:
        return pd.DataFrame(columns=COLS)
    raw = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    raw["t"] = pd.to_datetime(raw["t"], utc=True)
    return raw.drop_duplicates("t").set_index("t").sort_index()[COLS]


def _cached(cfg: dict, kind: str, symbol: str, timeframe: str, adjustment: str, start, end) -> pd.DataFrame:
    folder = DATA / kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}.parquet"
    if cfg["data"].get("refresh") or not path.exists():
        df = _download(cfg, symbol, timeframe, adjustment, start, end)
        df.to_parquet(path)
    return pd.read_parquet(path)


def download_all(cfg: dict, workers: int = 3) -> None:
    """Fill the cache: daily bars (two adjustments) for candidates and the benchmark, then 15-minute bars."""
    d = cfg["data"]
    syms = _symbols(cfg)
    daily_start = (pd.Timestamp(str(d["start"])) - pd.Timedelta(days=60)).date()
    calendar(cfg)
    jobs = [("daily_split", s, "1Day", "split", daily_start) for s in syms + [cfg["extension"]["benchmark"]]]
    jobs += [("daily_raw", s, "1Day", "raw", daily_start) for s in syms]
    jobs += [("bars_15m", s, d["intraday_timeframe"], d["intraday_adjustment"], daily_start) for s in syms]

    def run(job):
        kind, sym, tf, adj, start = job
        t0 = time.time()
        df = _cached(cfg, kind, sym, tf, adj, start, d["end"])
        print(f"{kind} {sym} {len(df)} rows {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, jobs))
    _stamp(DATA / "download.json", {"source": d["bars_source"], "symbols": syms, "feed": d["feed"],
                                    "intraday": f"{d['intraday_timeframe']} {d['intraday_adjustment']}",
                                    "start": str(daily_start), "end": str(d["end"])})


def daily(cfg: dict, adjustment: str = "split") -> dict[str, pd.DataFrame]:
    """Daily bars per symbol, indexed by trading date."""
    out = {}
    syms = _symbols(cfg) + ([cfg["extension"]["benchmark"]] if adjustment == "split" else [])
    for s in syms:
        p = DATA / f"daily_{adjustment}" / f"{s}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df.index = df.index.tz_convert(cfg["data"]["timezone"]).date
        out[s] = df
    return out


def intraday(cfg: dict, symbol: str, cal: pd.DataFrame | None = None) -> pd.DataFrame:
    """Regular-session 15-minute bars of one symbol, indexed by bar start in New York time."""
    cal = calendar(cfg) if cal is None else cal
    raw = pd.read_parquet(DATA / "bars_15m" / f"{symbol}.parquet")
    if raw.empty:
        return raw
    raw.index = raw.index.tz_convert(cfg["data"]["timezone"])
    return regular_session(raw, cal)


def regular_session(bars: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Keep bars that start at or after the open and before the close of that day's session (early closes included)."""
    b = bars.copy()
    b["date"] = b.index.date
    b["hhmm"] = b.index.strftime("%H:%M")
    b = b.join(cal.set_index("date")[["open", "close"]].rename(columns={"open": "s_open", "close": "s_close"}),
               on="date", how="inner")
    keep = (b["hhmm"] >= b["s_open"]) & (b["hhmm"] < b["s_close"])
    return b.loc[keep, COLS + ["date", "hhmm"]]


def first_version_trades(root=ROOT) -> pd.DataFrame:
    """The trades file my submitted script saved (kept in original_python/)."""
    t = pd.read_csv(root / "original_python" / "first_version_orb_trades.csv")
    t["Date"] = pd.to_datetime(t["Date"]).dt.date
    return t


def profile(cfg: dict, cal: pd.DataFrame) -> dict:
    """Per symbol: first day, sessions, full sessions, zero-volume bars and broken high/low bars."""
    rows = []
    for s in _symbols(cfg):
        b = intraday(cfg, s, cal)
        per_day = b.groupby("date").size()
        bad = ((b["high"] < b[["open", "close"]].max(axis=1)) | (b["low"] > b[["open", "close"]].min(axis=1))).sum()
        rows.append({"symbol": s, "first_day": str(per_day.index.min()), "sessions": int(per_day.size),
                     "full_sessions": int((per_day == 26).sum()), "short_sessions": int((per_day < 26).sum()),
                     "bars": int(len(b)), "zero_volume_bars": int((b["volume"] == 0).sum()), "bad_hilo": int(bad)})
    return {"symbols": rows}


if __name__ == "__main__":
    from .config import load_config
    download_all(load_config())
