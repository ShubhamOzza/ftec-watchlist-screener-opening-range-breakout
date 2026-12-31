"""Write notebooks/Watchlist_Screener_ORB.ipynb (executed afterwards with nbconvert).

The notebook reloads the cached Alpaca bars, recomputes the main numbers and checks each against reports/results.json.
Prose numbers are {{tokens}} rendered by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Watchlist_Screener_ORB.ipynb"

CELLS = [
("md", """# How should a day trader pick the stocks to watch each morning, and does a 15-minute opening range breakout on them make money?

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) put it simply: "You are a day trader. How do you find a
group of stocks to monitor every day? Back-test a day trading strategy using your criteria. Explain your strategy in
detail." My answer was a screener that keeps the busiest and most volatile of 30 liquid US stocks, and an opening range
breakout (ORB) on the top eight. Over {{results.prose.first_window_sessions}} sessions it turned $100,000 into
${{targets.first_version.final_equity:,.0f}}. This notebook rebuilds that work after submission and asks whether the
result holds once every input is one a trader could have known at 09:45.

Short version. The rebuild reproduces my first version: the same eight stocks, and all
{{results.reproduce.n_engine_found}} of its trades before the volume filter, to a correlation of
{{results.reproduce.r_corr_engine:.4f}} in R.
But the first version used three inputs that were not known when it traded. With those fixed, the same 60 sessions
give {{results.ladder.pit_mean_R:+.3f}} R per trade instead of {{results.ladder.first_mean_R:+.3f}}. Over eleven years
the point-in-time rule makes {{results.long.t_mean_R:+.3f}} R per trade after 2 bps a side, an interval that includes
zero, and a cost of {{results.long.breakeven_cost_bps_per_side:.1f}} bps a side wipes it out.

Main results.

* Screener on {{results.reproduce.window_end}}: {{results.reproduce.screener_same?the same eight stocks as my first version|a different list from my first version}}.
* First version's window, its rules on Alpaca bars: {{results.reproduce.n_mine}} of its {{results.reproduce.n_first}}
  trades pass the filters; the other {{results.reproduce.n_missing}} sit just under its volume threshold.
* Same window, point in time: {{results.ladder.pit_trades}} trades, {{results.ladder.pit_mean_R:+.3f}} R per trade,
  {{results.ladder.pit_return:+.1%}} on the account.
* 2016 to 2026, point in time: {{results.long.t_n:,}} trades, {{results.long.t_mean_R:+.3f}} R per trade (95% interval
  {{results.long.ci_lo:+.3f}} to {{results.long.ci_hi:+.3f}}), Sharpe {{results.long.uncapped.sharpe:.2f}} against
  {{results.long.spy.sharpe:.2f}} for SPY.
* {{results.n_claims_hold}} of the {{results.prose.n_claims}} claims I registered before running anything hold."""),

("md", """## 0. Setup

The code lives in `src/orb`. `data.py` downloads and caches the bars, `screener.py` builds the morning watchlist,
`backtest.py` runs the ORB on whole matrices of days, `metrics.py` holds the statistics and `run_all.py` runs every
step and writes `reports/results.json`. Every number in the text below is read from that file. The cells recompute the
main ones from the cached bars and check that they match."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from orb import data
from orb.backtest import simulate, sequential_equity
from orb.config import load_config
from orb.metrics import trade_stats, cluster_bootstrap_mean, deflated_sharpe
from orb.run_all import Book, on_list, SLOTS
from orb.screener import screen, daily_watchlists

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
targets = json.loads((ROOT / "paper" / "targets.json").read_text(encoding="utf-8"))
FV, EXT = cfg["first_version"], cfg["extension"]
S = {**FV["screener"], **FV["strategy"]}
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / "figures" / f"{name}.png")))

def same(a, b, tol=1e-9):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)

book = Book(cfg)       # every stock's bars as day x 15-minute matrices, plus the daily screener inputs
print(len(book.syms), "stocks loaded")"""),

("md", """## 1. The assignment, and where I left off

The brief had three parts: say how I find the stocks to watch each day, backtest a day trading strategy on them, and
explain the strategy in detail. It encouraged using an LLM to write and explain the code.

My first version (unchanged in `original_python/`, with the trades file it saved) did this:

1. Take 30 liquid US stocks I wrote down by hand: the large technology names, a few volatile ones such as COIN, MARA,
   SMCI and MSTR, and a handful from other sectors (JPM, XOM, F, DIS).
2. Keep the stocks priced between ${{config.first_version.screener.price_min:.0f}} and
   ${{config.first_version.screener.price_max:.0f}}, with a 20-day average dollar volume above
   ${{config.first_version.screener.dollar_volume_min_musd:.0f}}M and a 14-day ATR above
   {{config.first_version.screener.atr_pct_min:.0f}}% of the price. Rank the survivors half on dollar volume and half
   on ATR, and watch the top {{config.first_version.screener.watchlist_size}}.
3. On each of the eight, trade the first 15-minute bar's range: enter on the first close outside it, stop at the other
   side, target at {{config.first_version.strategy.reward_risk:.0f}} times the risk, out at the close. Skip days where
   the range is too narrow, too wide, or the day's volume is too light.
4. Risk {{config.first_version.strategy.risk_fraction:.0%}} of equity per trade, charge
   {{config.first_version.strategy.cost_per_side:.2%}} per side, run it over the last 60 days of Yahoo 15-minute bars.

It reported {{targets.first_version.n_trades}} trades from {{targets.first_version.first_date}} to
{{targets.first_version.last_date}}, a win rate of {{targets.first_version.win_rate:.1%}}, a mean of
{{targets.first_version.mean_R:.2f}} R per trade and {{targets.first_version.total_return:+.1%}} on the account. This is
what I changed and why:"""),

("md", """| | First version | This version | Why |
|---|---|---|---|
| Data | Yahoo, 60 days of 15-minute bars | Alpaca consolidated (SIP) bars, {{results.data.first_day}} to {{results.data.last_day}} | 54 trades cannot tell skill from luck; Yahoo keeps 15-minute bars for 60 days only |
| Watchlist | chosen once, with the last day's numbers | rerun every morning on data through the prior close | a list chosen at the end knows which stocks turned out busy and volatile |
| Volume filter | the whole day's volume against the 20-day average | the opening bar's volume against its own 20-day average | at 09:45 the day's volume is not known yet |
| ATR and average volume | include the trading day | through the prior close | the same reason |
| Baselines | none | a coin-flip side, the stocks left off the list, SPY | a return means little without something to compare it with |
| Costs | 2 bps per side | 2, 5 and 10 bps, plus the break-even cost | ORB trades are short, so costs decide the answer |
| Leverage | uncapped | also a cap of 50% of equity per trade | a tight range can mean a position several times the account |
| Many variants | one | 24 variants, judged with the deflated Sharpe ratio | trying many settings and keeping the best inflates the Sharpe ratio |
| Sharpe ratio | days with a trade only | every session, a day without a trade counts as 0% | leaving out flat days overstates it |"""),

("md", """## 2. How I pick the stocks to watch

The brief's first question is the screener, so I explain it before the strategy. A day trader needs three things from
a stock: it must be cheap enough to size sensibly, busy enough to get in and out without moving the price, and
volatile enough to move further in a day than costs eat. My screener measures each one from daily bars:

* price, the raw close a trader saw that day (between ${{config.first_version.screener.price_min:.0f}} and
  ${{config.first_version.screener.price_max:.0f}});
* liquidity, the 20-day average of shares traded times the close, in dollars (above
  ${{config.first_version.screener.dollar_volume_min_musd:.0f}}M a day);
* range, the 14-day average true range over the close (above {{config.first_version.screener.atr_pct_min:.0f}}%). The
  true range is the larger of the day's high minus low and the gap from the prior close, so overnight jumps count.

Stocks that pass all three are ranked by the average of two percentile ranks, one for dollar volume and one for ATR,
and the top {{config.first_version.screener.watchlist_size}} form the watchlist. The cell runs the screener on
{{results.reproduce.window_end}}, the last day of my first version's window, with that day's numbers, as my first
version did."""),

("code", """run = pd.Timestamp(str(FV["run_date"])).date()
day = pd.DataFrame({k: book.same[k].loc[run] for k in book.syms}).T
scr = screen(day, S)
picked = sorted(scr.index[scr["watchlist"]])
assert picked == res["reproduce"]["watchlist_alpaca"]
scr[["price", "dollar_volume_musd", "atr_pct", "passed", "score", "watchlist"]].round(2)"""),

("code", """fig("fig1_screener")"""),

("md", """The screener picks {{results.prose.watchlist}}, which is {{results.reproduce.screener_same?exactly the list my first version picked from Yahoo data|not the list my first version picked}}.
The chart shows the logic: the picks sit up and to the right, busy and volatile. MU has the largest volume and a wide
range but costs more than ${{config.first_version.screener.price_max:.0f}}, so the price band drops it. JPM falls under
the ATR floor. MARA passes the volatility test easily but trades too little.

One thing the screener cannot fix is the list it starts from. I wrote down the 30 candidates in 2026, and several of
them (PLTR, ARM, SMCI, MSTR, COIN) are on the list partly because they became famous. A trader in 2016 would not have
picked the same 30. I keep that in mind for every result below."""),

("md", """## 3. The strategy in detail

The opening range breakout is an old day trading rule. The idea is that the first minutes of trading show where buyers
and sellers disagree; if the price then closes outside that range, the side that won may keep pushing for the rest of
the day. Zarattini, Barbon and Aziz (2024) test a 5-minute version on US stocks "in play", chosen by how much the first
five minutes traded against their usual level. My rule uses 15-minute bars:

1. The 09:30 to 09:45 bar sets the range: its high and its low.
2. Skip the day if the range is under {{config.first_version.strategy.or_min_pct:.1%}} of the price (too little
   information), over {{config.first_version.strategy.or_max_atr}} times the 14-day ATR (the stop would be so far that a
   2R target is out of reach), or if volume is light (no reason for the stock to move today).
3. Buy at the close of the first later bar that closes above the range high, or sell short at the close of the first
   bar that closes below the range low. Using the close rather than a touch avoids buying a spike that reverses within
   the bar.
4. The stop goes at the other side of the range and the target at {{config.first_version.strategy.reward_risk:.0f}}
   times the distance from entry to stop. From the next bar on, a bar that touches the stop closes the trade there; one
   that touches the target closes it at the target. If one bar touches both, I assume the stop came first, which is the
   cautious choice. Anything still open is closed at the last bar of the day, so nothing is held overnight.
5. Costs of {{config.first_version.strategy.cost_per_side:.2%}} come off both the entry and the exit price.

I measure each trade in R: the profit per share over the risk per share at entry. A stopped trade is about -1 R and a
trade that reaches the target is about +2 R. With only those two outcomes, the rule breaks even at a win rate of
{{results.prose.breakeven_win_rate:.0%}}, the same win-rate and take-profit arithmetic as the course's day trading
notes. Sizing turns R into money: risking {{config.first_version.strategy.risk_fraction:.0%}} of equity per trade, a
+2 R trade adds about 2% to the account.

Here is one trade, the {{results.example.ticker}} short on {{results.example.date}} that reached its target."""),

("code", """ex = res["example"]
m = book.mats[ex["ticker"]]
i = int(np.flatnonzero(m["dates"] == pd.Timestamp(ex["date"]).date())[0])
same(m["high"][i, 0], ex["or_high"]); same(m["low"][i, 0], ex["or_low"])
pd.DataFrame({"time": SLOTS[: m["n_bars"][i]], "high": m["high"][i, : m["n_bars"][i]],
              "low": m["low"][i, : m["n_bars"][i]], "close": m["close"][i, : m["n_bars"][i]]}).head(6)"""),

("code", """fig("fig2_example_trade")"""),

("md", """The first bar ranged from ${{results.example.or_low:.2f}} to ${{results.example.or_high:.2f}}. The {{results.example.entry_time}}
bar closed below the low, so the rule sold short at ${{results.example.entry:.2f}} after costs, with the stop at
${{results.example.stop:.2f}} and the target twice the risk below, at ${{results.example.target:.2f}}. The
{{results.example.exit_time}} bar touched the target and the trade made {{results.example.R:.2f}} R. Most days are not
like this, as section 8 shows."""),

("md", """## 4. The data

All prices come from Alpaca's market data API (consolidated SIP feed): 15-minute bars for the 30 stocks, daily bars
split-adjusted and raw, SPY daily bars, and Alpaca's trading calendar, which marks the early-close days. Split
adjustment keeps prices and volumes on one basis across splits; the price band uses the raw close, which is what a
trader saw. The download is cached in `data/` and not committed, since the vendor does not allow redistribution."""),

("code", """prof = pd.read_csv(ROOT / "reports" / "data_profile.csv")
assert int(prof["bars"].sum()) == res["data"]["n_bars"]
prof.sort_values("first_day", ascending=False).head(10)"""),

("md", """There are {{results.data.n_bars:,}} regular-session bars from {{results.data.first_day}} to
{{results.data.last_day}}, with {{results.data.zero_volume_bars}} zero-volume bars and {{results.data.bad_hilo}} bars
whose high or low is inconsistent with the open and close. {{results.data.n_late_listings}} stocks have Alpaca histories that start
later ({{results.prose.late_listings}}), most because they listed later; each enters the screener once it has
{{config.extension.min_history_days}} daily bars, so a stock is never screened before a trader could have seen it. A
normal session has 26 bars; early closes have fewer, and the rule needs at least
{{config.first_version.strategy.min_bars}}."""),

("md", """## 5. Reproducing my first version

Three checks, from the simplest up. First, the saved trades file: its profit and equity columns should follow from its
R column with 1% compounding risk. Second, the screener, done above. Third, the rules themselves, rerun on Alpaca bars
with the same eight stocks over the same {{results.reproduce.window_sessions}} sessions
({{results.reproduce.window_start}} to {{results.reproduce.window_end}})."""),

("code", """fvt = data.first_version_trades()
eq = sequential_equity(fvt["R"], S["equity_start"], S["risk_fraction"])
same((eq["Equity"] - fvt["Equity"]).abs().max(), res["reproduce"]["size_gap_usd"], 1e-6)
tab("first_vs_rerun")"""),

("md", """The equity column follows from the R column to ${{results.reproduce.size_gap_usd:.3f}}, so the sizing is what the
script said. Rerun on Alpaca bars, the filtered rules find {{results.reproduce.n_found}} of the
{{results.reproduce.n_first}} trades and no trade the first version did not have. Before the filters, the engine finds
all {{results.reproduce.n_engine_found}}, on the same side, with R matching to a correlation of
{{results.reproduce.r_corr_engine:.4f}}. The {{results.reproduce.n_missing}} that drop out all fail the volume test,
with ratios from {{results.reproduce.missing_rvol_min:.3f}} to {{results.reproduce.missing_rvol_max:.3f}} against the
threshold of {{config.first_version.strategy.rvol_min}}. Alpaca's daily volume includes pre-market and after-hours
trades: over this window it is a median {{results.reproduce.daily_over_session_volume:.2f}} times the sum of the same
day's regular-session bars. The filter divides session volume by that daily average, so borderline days fall just
short. My first version used Yahoo's daily volume, whose old figures I can no longer download, so this is the likely
cause rather than a proven one.
Claim c1 asked for at least 80%, and {{results.reproduce.share_found:.1%}} is just over it."""),

("code", """both = pd.read_csv(ROOT / "reports" / "first_version_vs_rerun.csv")
both[both["R_mine"].isna()][["ticker", "Date", "Side", "R", "R_engine", "rvol_day"]].round(3)"""),

("md", """## 6. Three things my first version could not have known at 09:45

The first version decides at about 09:45 but uses three inputs from later:

* L1, the volume filter, compares the whole day's volume, which keeps trading until 16:00, with the 20-day average;
* L2, the ATR and average volume used on a day include that day's own bar;
* L3, the watchlist is chosen with the last day's numbers and then traded over the 60 sessions before it.

The fix for each uses only what is known at 09:45. For L1, the opening bar's volume against its own average over the
prior 20 sessions, the same idea as the "in play" test in Zarattini, Barbon and Aziz (2024). For L2, values through the
prior close. For L3, the screener rerun every morning. The table fixes one at a time and then all three, on the same
60 sessions."""),

("code", """tab("ladder")"""),

("code", """fig("fig3_lookahead")"""),

("md", """The first version's {{results.ladder.first_mean_R:+.3f}} R per trade falls to {{results.ladder.pit_mean_R:+.3f}}
with all three fixed, and the account goes from {{results.ladder.first_return:+.1%}} to
{{results.ladder.pit_return:+.1%}}. Almost all of the fall comes from the volume filter: fixing L1 alone gives
{{results.ladder.l1_mean_R:+.3f}}. The whole day's volume says, in effect, "this stock was busy all day", and a stock
that moved a lot after the breakout was busy all day. So the filter kept the days where the breakout had worked. The
point-in-time version trades more ({{results.ladder.pit_trades}} trades on {{results.ladder.pit_stocks}} stocks),
because the morning lists over these 60 sessions also included {{results.prose.window_extra_names}}."""),

("md", """## 7. Design of the eleven-year test

| Choice | Setting | Why |
|---|---|---|
| Sample | {{results.long.start}} to {{results.long.end}}, {{results.long.sessions:,}} sessions | all of Alpaca's SIP history |
| Rules | the first version's, with L1, L2 and L3 fixed | the question is what a trader could have done |
| Periods | 2016 to 2024 and 2025 to 2026 reported apart | the rules and the stock list were written in 2026 |
| Uncertainty | bootstrap of whole days, {{config.extension.bootstrap.draws:,}} draws | trades on one day move together, so resampling trades would make the interval too narrow |
| Sharpe ratio | daily, every session, annualized with 252 | a day with no trade is a 0% day |
| Baselines | coin-flip side ({{config.extension.random_direction.draws:,}} draws, simulated), the candidates left off the list, SPY | does the breakout side, the screener or the whole idea add anything |
| Costs | 2, 5 and 10 bps per side | costs differ by broker, stock and year, so I test three levels and the break-even |
| Leverage | 1% risk per trade; also notional capped at {{config.extension.leverage.notional_cap:.0%}} of equity | eight trades at the cap stay within 4x day-trading margin |
| Variants | opening range 15, 30, 60 minutes x target 1, 1.5, 2, 3 R x filters on or off | to see how much the result depends on the settings |

There is no model to fit, so there is no training set. The rules were fixed before this test, which makes the whole
eleven years out of sample for the rules, though not for the stock list."""),

("md", """## 8. Eleven years, point in time"""),

("code", """base = pd.read_csv(ROOT / "reports" / "trades_point_in_time.csv", parse_dates=["date"])
st = trade_stats(base["R"])
same(st["mean_R"], res["long"]["t_mean_R"])
lo, hi = cluster_bootstrap_mean(base["R"], base["date"], EXT["bootstrap"]["draws"], EXT["bootstrap"]["seed"])
same(lo, res["long"]["ci_lo"]); same(hi, res["long"]["ci_hi"])
tab("periods")"""),

("code", """fig("fig4_equity")"""),

("md", """The point-in-time rule took {{results.long.t_n:,}} trades on {{results.long.n_days_with_trade:,}} of
{{results.long.sessions:,}} sessions. It wins {{results.long.t_win_rate:.1%}} of them and averages
{{results.long.t_mean_R:+.3f}} R, with a 95% interval from {{results.long.ci_lo:+.3f}} to {{results.long.ci_hi:+.3f}}.
Zero is inside the interval, so claim c4 fails. Both periods look alike: {{results.long.history_mean_R:+.3f}} R before
2025 and {{results.long.recent_mean_R:+.3f}} R after, neither clear of zero.

At 1% risk per trade the account grows {{results.long.uncapped.total_return:+.1%}} over eleven years, with a worst
drawdown of {{results.long.uncapped.max_drawdown:.1%}} and a Sharpe ratio of {{results.long.uncapped.sharpe:.2f}}.
SPY's price alone grew {{results.long.spy.total_return:+.1%}} (Sharpe {{results.long.spy.sharpe:.2f}}). Left out of the
count, days without a trade would lift the ORB's Sharpe ratio to {{results.long.uncapped.sharpe_traded_days_only:.2f}},
which is how my first version measured it.

The median trade needs a position of {{results.long.notional_median:.0%}} of equity to risk 1%,
but {{results.long.notional_over_cap:.0%}} of trades would need more than half the account and
{{results.long.notional_over_1:.1%}} more than all of it. Capping each trade at half the account gives
{{results.long.capped.total_return:+.1%}}. And {{results.long.gap_through_share_of_stops:.0%}} of stops were hit by a
bar that opened beyond the stop, so filling exactly at the stop is not flattering the results here."""),

("code", """tab("costs")"""),

("md", """Before costs the average trade makes {{results.long.gross_mean_ret_bps:.1f}} bps of the
price, so the rule breaks even at {{results.long.breakeven_cost_bps_per_side:.1f}} bps per side. At 5 bps the eleven years
end at {{results.long.return_by_cost.bps5:+.1%}}. Whatever edge there is fits inside a few basis points of
cost."""),

("md", """## 9. Baselines: the side, the screener and the market

The coin-flip test keeps every trade's day, stock, entry bar and stop distance, and picks the side at random. If the
breakout's direction carries no information, the real trades should look like a typical draw."""),

("code", """rng = np.random.default_rng(EXT["random_direction"]["seed"])
RL, RS = base["R_long"].to_numpy(), base["R_short"].to_numpy()
flips = rng.integers(0, 2, size=(EXT["random_direction"]["draws"], len(base))).astype(bool)
draws = np.where(flips, RL[None, :], RS[None, :]).mean(axis=1)
same(np.quantile(draws, 0.95), res["random"]["p95"])
pd.Series({"breakout side": st["mean_R"], "coin flip, 5th pct": np.quantile(draws, 0.05),
           "coin flip, median": np.median(draws), "coin flip, 95th pct": np.quantile(draws, 0.95)}).round(4)"""),

("code", """fig("fig6_random_side")"""),

("md", """Only {{results.random.share_above_actual:.1%}} of the coin-flip draws do as well as the breakout side, so claim c5
holds: the breakout's direction carries a little information. A coin flip averages {{results.random.p50:+.3f}} R, below zero because a
random side pays costs and the 2R target rarely fills. The breakout's {{results.long.t_mean_R:+.3f}} R is better than a
guess but not by enough to pay 5 bps a side.

The screener test runs the same point-in-time rules on the candidates left off each morning's list."""),

("code", """fig("fig5_by_year")"""),

("md", """Trades on the watchlist average {{results.long.t_mean_R:+.3f}} R and trades on the stocks left off average
{{results.screener_value.off_mean_R:+.3f}} R. The difference, {{results.screener_value.diff:+.3f}}, has a 95% interval
from {{results.screener_value.diff_lo:+.3f}} to {{results.screener_value.diff_hi:+.3f}}, and the list beats the rest in
{{results.screener_value.years_list_beats_off}} of {{results.long.n_years}} years. So claim c6 fails: the screener picks
stocks that are easy to trade, but it does not pick stocks on which the breakout works better."""),

("md", """## 10. Where the trades win and lose

These splits were not part of my plan; I looked at them after the main results, so they are leads, not findings."""),

("code", """pd.DataFrame({
    "trades": [ (base["how"] == h).sum() for h in ("stop", "target", "close") ],
    "mean R": [ base.loc[base["how"] == h, "R"].mean() for h in ("stop", "target", "close") ],
}, index=["stopped", "target", "closed at 16:00"]).round(3)"""),

("md", """{{results.long.share_close:.0%}} of trades are still open at the close, averaging {{results.long.mean_R_close:+.3f}} R.
Only {{results.long.share_target:.1%}} reach the 2R target and {{results.long.share_stop:.0%}} are stopped. So the rule
mostly holds a breakout to the close, and the target matters less than it looks. Longs average
{{results.long.mean_R_long:+.3f}} R and shorts {{results.long.mean_R_short:+.3f}}; in a decade when SPY rose
{{results.long.spy.total_return:+.0%}}, the short side earned nothing."""),

("code", """pd.read_csv(ROOT / "reports" / "mean_R_by_entry_hour.csv").rename(columns={"h": "entry hour", "count": "trades", "mean": "mean R"}).round(3)"""),

("md", """Trades entered on the 09:45 bar, the first one allowed, average {{results.long.mean_R_entry_first:+.3f}} R
({{results.long.n_entry_first:,}} trades); the {{results.long.n_entry_later:,}} later entries average
{{results.long.mean_R_entry_later:+.3f}}. A breakout that comes at once may be the real "in play" signal, and a slow one
a drift that reverses. I found this by looking, so it would need its own test on new data before I trusted it. By
stock, {{results.long.stocks_positive}} of {{results.long.stocks_traded}} have a positive mean, from
{{results.long.worst_stock}} ({{results.long.worst_stock_R:+.3f}}) to {{results.long.best_stock}}
({{results.long.best_stock_R:+.3f}})."""),

("md", """## 11. Twenty-four variants and the deflated Sharpe ratio

A backtest that tries many settings and reports the best one overstates its Sharpe ratio. Bailey and Lopez de Prado
(2014, Eq. 2, p. 8) give the expected best Sharpe ratio among N tries when the true value is zero,

SR0 = sqrt(Var[SR_n]) x ((1 - g) x Z^-1(1 - 1/N) + g x Z^-1(1 - 1/(N e))), with g = 0.5772,

and the deflated Sharpe ratio is the probability that the chosen variant's true Sharpe ratio is above SR0, allowing for
the sample length, skew and fat tails. I ran all 24 variants and computed it for my base variant and for the best."""),

("code", """tab("grid")"""),

("code", """fig("fig8_grid")"""),

("md", """{{results.grid.n_positive_sharpe}} of {{results.grid.n_variants}} variants have a positive Sharpe ratio, from
{{results.grid.sharpe_min:.2f}} to {{results.grid.sharpe_max:.2f}}. The best is a {{results.grid.best_or}}-minute range
with a {{results.grid.best_rr:g}} R target and the filters on. The 15-minute range has the highest Sharpe ratio for every target, with
the filters on and off, which fits the entry-time split above. My base variant's deflated Sharpe ratio is
{{results.grid.base.dsr:.2f}} and the best variant's {{results.grid.best.dsr:.2f}}, both far under
{{config.extension.deflated_sharpe.threshold}}. Claim c7 fails: once I allow for having tried 24 versions, none is
convincing."""),

("md", """## 12. My first version's 60 sessions, in context

If the rule has no real edge, how did my first version make {{targets.first_version.total_return:+.1%}} in 60 sessions?
The chart compares that number with every 60-session window of the point-in-time strategy from 2016 to 2026."""),

("code", """fig("fig7_rolling60")"""),

("md", """The point-in-time strategy's 60-session returns center on {{results.rolling.p50:+.1%}};
{{results.rolling.share_positive:.0%}} of windows are positive and the 90th percentile is
{{results.rolling.p90:+.1%}}. My first version's result sits at the {{results.rolling.percentile_first:.1%}} point, so
claim c8 holds: only {{results.prose.first_window_share_above:.1%}} of windows did better. The same 60 sessions under
point-in-time rules returned {{results.rolling.pit_window_return:+.1%}}. The look-ahead in the volume filter and a
watchlist chosen with that window's own numbers explain the gap."""),

("md", """## 13. The claims

I wrote these eight claims into `config.yaml` and committed them before running any of the analysis."""),

("code", """tab("claims")"""),

("md", """{{results.n_claims_hold}} of {{results.prose.n_claims}} hold. The reproduction claims (c1, c2) and the look-ahead
claim (c3) hold. Of the claims about the strategy, only the weakest one holds: the breakout side beats a coin flip
(c5). The rule has no edge whose interval clears zero (c4), the screener does not improve it (c6), the best variant
does not survive the deflated Sharpe ratio (c7), and my first version's result was an unusually good window (c8)."""),

("md", """## 14. Re-evaluation

What reproduces. The screener and the trading engine. On Alpaca bars the screener picks my first version's eight
stocks, the engine finds every one of its {{results.reproduce.n_engine_found}} trades with the same side and R, and
the sizing matches to a fraction of a cent. The only difference is {{results.reproduce.n_missing}} borderline days on the
volume filter, which line up with Alpaca counting extended-hours volume.

What does not. The profit. Three causes, in order of size:

1. The whole-day volume filter used information from after the trade, and it selected the days on which the breakout
   had worked. Fixing it alone turns {{results.ladder.first_mean_R:+.3f}} R into {{results.ladder.l1_mean_R:+.3f}}.
2. The window was lucky. Among all 60-session windows, the first version's return is at the
   {{results.rolling.percentile_first:.1%}} point.
3. The edge before costs is small, {{results.long.gross_mean_ret_bps:.1f}} bps per trade. It survives
   {{config.first_version.strategy.cost_per_side:.2%}} per side but not 5 bps, which turns the eleven years into a
   loss.

What I got wrong. I treated the day's volume as a filter without asking when it is known, which is the classic
look-ahead mistake in intraday backtests. I chose the watchlist once, at the end, and traded the past with it. I
reported a Sharpe ratio on trading days only. And I judged a strategy on 54 trades.

Against my proposal:"""),

("md", """| What I proposed or expected | What happened |
|---|---|
| c1 and c2 hold roughly | both hold; the screener matches exactly and the engine finds all {{results.reproduce.n_engine_found}} trades |
| c3 holds | holds, and most of the fall comes from one input, the volume filter |
| c4 fails | fails; {{results.long.t_mean_R:+.3f}} R with an interval from {{results.long.ci_lo:+.3f}} to {{results.long.ci_hi:+.3f}} |
| c5 fails | holds, which I did not expect; the breakout side is better than a coin flip, though not by enough to pay 5 bps a side |
| c6 a coin toss | fails |
| c7 fails | fails; deflated Sharpe ratio {{results.grid.base.dsr:.2f}} |
| c8 holds | holds; the {{results.rolling.percentile_first:.1%}} point |"""),

("md", """Changes after pre-registration. The grid's "filters: [on, off]" setting is read by YAML as true and false, so the
first run used filters off for every variant; the code now reads both spellings and the config is unchanged. I added
three outputs that were not in the plan, all labelled as such: the check of why ten trades drop out of the
reproduction, the splits by exit type and entry time in section 10, and the daily return file behind the portfolio
card. No setting, threshold or claim changed.

What I would do next. Test the first-bar entry on a fresh set of stocks and years before trusting it. Replace the
hand-picked 30 with a rule-based universe, such as the most traded stocks each month, to remove the selection bias.
Use quotes rather than bars to measure the real spread at 09:45, since costs decide the answer."""),

("md", """## 15. Wrap up

How should a day trader pick the stocks to watch each morning? By rules that use only what is known before the open:
price, average dollar volume and ATR through yesterday's close, plus the opening bar's volume against its own
average. My screener does that well, and on Alpaca data it picks the same eight stocks my first version did.

Does a 15-minute opening range breakout on those stocks make money? Not in a way I could rely on. With every input
known at 09:45 it made {{results.long.t_mean_R:+.3f}} R per trade over eleven years after 2 bps a side, an amount
whose interval includes zero, that disappears at {{results.long.breakeven_cost_bps_per_side:.1f}} bps, and that does
not survive allowing for the 24 variants I tried. My first version's {{targets.first_version.total_return:+.1%}} came
from a volume filter that peeked at the rest of the day and from a lucky 60 sessions."""),

("md", """## References

Bailey, D. H., and Lopez de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest
overfitting and non-normality. Journal of Portfolio Management, 40(5), 94-107.

Zarattini, C., Barbon, A., and Aziz, A. (2024). A profitable day trading strategy for the U.S. equity market. Swiss
Finance Institute Research Paper No. 24-98.

FTEC 6V96 course notes, Algo Trading Model (AT_1): day trading, win rate and take-profit arithmetic.

Alpaca Markets. Market Data API v2, historical stock bars (SIP feed) and trading calendar."""),
]


CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs)
    are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
