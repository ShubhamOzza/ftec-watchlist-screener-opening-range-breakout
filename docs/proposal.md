# Proposal: a morning watchlist and a 15-minute opening range breakout, checked without hindsight

Written before this rebuild ran any analysis. The original was Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech,
Spring 2026): "You are a day trader. How do you find a group of stocks to monitor every day? Back-test a day trading
strategy using your criteria. Explain your strategy in detail." I submitted a Python script; this repository rebuilds
it after submission.

## Question

How should a day trader pick the stocks to watch each morning, and does a 15-minute opening range breakout (ORB) on
those stocks make money once every input is one the trader could have known at 09:45?

## What my first version did

It screened 30 liquid US stocks on price ($20 to $500), 20-day average dollar volume (above $500M) and 14-day ATR as a
share of price (above 2%), ranked the survivors half on dollar volume and half on ATR, and kept the top eight. On
those eight it traded the first 15-minute bar's range: enter on the first close outside it, stop at the other side,
target at twice the risk, flat at the close, 2 bps per side, risking 1% of equity per trade. Over 60 sessions it
reported 54 trades and $100,000 growing to about $123,900.

## Why it is worth redoing

Three inputs in that script were not known at the time of the trade:

1. The relative-volume filter compares the whole day's volume with the 20-day average, so a 09:45 decision uses volume
   that trades until 16:00.
2. The ATR and average volume used on a day include that day.
3. The watchlist is chosen with the last day's numbers and then traded over the 60 sessions before it, so the stocks
   were picked knowing how volatile and busy they turned out to be.

There is a fourth problem I cannot fully fix: the 30 candidates were written down in 2026, and the list leans towards
stocks that became famous (PLTR, ARM, SMCI, MSTR, COIN). I report results for 2016 to 2024 and 2025 to 2026 separately
and say plainly that the candidate list is hand-picked.

Sixty sessions and 54 trades are also too few to tell skill from luck. Yahoo keeps 15-minute bars for 60 days only;
Alpaca's consolidated feed goes back to 2016, which gives about eleven years.

## Data

Alpaca market data API v2, SIP feed: 15-minute bars for the 30 candidates, daily bars split-adjusted and raw, SPY
daily bars, and Alpaca's trading calendar for early closes. Everything is downloaded by code into data/, which is not
committed. Nothing is simulated except the coin-flip baseline and the bootstrap, which are labelled as such.

## Plan

1. Reproduce: check that the saved trades file's profit and equity columns follow from its R column, rerun the first
   version's rules on Alpaca bars over its window with its eight stocks (c1), and rerun its screener as of 2026-08-10
   (c2).
2. Fix the three look-ahead problems one at a time on the same window (c3).
3. Run the point-in-time screener and ORB on 2016 to 2026 (c4), with a coin-flip side baseline (c5), the same rules on
   the candidates left off each morning's list (c6), three cost levels and a cap on leverage.
4. A 24-variant grid (opening range 15, 30 or 60 minutes; target 1, 1.5, 2 or 3 R; filters on or off) and the
   deflated Sharpe ratio of the base variant given 24 tries (c7).
5. Where the first version's 60-session result sits among all rolling 60-session windows (c8).

There is no model to train: the screener and the rules are fixed in advance. The ML life cycle steps that apply are
data collection, validation against an earlier output, profiling, a time split into history and recent years,
baselines, out-of-sample reporting and an honest error analysis.

## What I expect

c1 and c2 to hold roughly (Yahoo and SIP bars differ slightly). c3 to hold. c4, c5 and c7 to fail: a plain ORB on
large US stocks is a well-known rule and I expect its edge after costs to be near zero. c6 is a coin toss. c8 to hold,
because a 24% gain in 60 sessions looks like a lucky window.

## Risks

Alpaca rate limits (requests retry with a pause). Stocks that listed after 2016 enter only once they have 21 daily
bars. Split-adjusted volumes can differ from what traders saw on the day; the volume filters compare a stock with its
own history, so the ratio is unchanged.
