# Research log

One entry per commit, mistakes included.

## Spring 2026: the submission

FTEC 6V96 Assignment 2. I wrote one Python script (now in `original_python/`) with an LLM's help, as the brief
encouraged: a 30-stock screener on price, 20-day dollar volume and 14-day ATR, and a 15-minute opening range breakout
on the top eight, tested on Yahoo's last 60 days of 15-minute bars. It saved 54 trades from 2026-05-14 to 2026-08-10
and a dashboard showing $100,000 growing to $123,918.55.

## Pre-registration (commit 1)

Before running any analysis I wrote `config.yaml` with the first version's settings (recorded after submission, not
pre-registered), the extension and eight claims, and `docs/proposal.md`. I named three look-ahead problems in the
first version from reading its code: the whole-day volume filter (L1), same-day ATR and average volume (L2) and a
watchlist chosen at the end of the window (L3). My expectations: c1, c2, c3 and c8 hold; c4, c5 and c7 fail; c6
unclear.

## Build (commit 2)

Data. Alpaca's SIP feed gave daily bars quickly and 15-minute bars at about five minutes a stock with three parallel
workers, about 50 minutes for all 30. MARA's Alpaca history starts on 2017-10-30, so it enters the screener from
then. No zero-volume or inconsistent bars.

Engine. I wrote the breakout as matrix operations over days and checked it against a bar-by-bar port of the first
version's loop on simulated bars: every side and R agree to 1e-9 (test). On real bars the engine finds all 54 saved
trades with the same side and R.

Mistakes and fixes during the build.

* YAML 1.1 reads `filters: [on, off]` as true and false, so my first grid run compared `True == "on"` and ran every
  variant with filters off. Found when the base variant's key was missing. The code now maps both spellings; the
  pre-registered config is unchanged.
* The look-ahead chart's labels printed the win rate instead of mean R (wrong tuple position in `itertuples`); fixed
  by using column names.
* The first reproduction run found 44 of 54 trades. I then checked the ten misses one by one: all are in the engine
  before filters, and all fail the volume test by a little (ratios 0.99 to 1.05 against 1.05). Alpaca's daily volume
  is a median 1.22 times its own regular-session total, because it includes extended hours. I added this diagnosis
  to `run_all` so the claim rests on stored numbers. It is an addition after pre-registration; c1 is judged as
  written (44/54 = 81.5%, above 80%).
* Several drafts of the text asserted things I had not measured (what a normal retail spread is, how Yahoo counts
  volume, that the spread across stocks looked like chance). I removed them or turned them into measured statements.
* The screener scatter's legend covered a label and the growth chart's axis ran years past the data; both fixed.

Additions after pre-registration, labelled in the notebook: the reproduction diagnosis above, the splits by exit type
and entry time (entries on the first allowed bar average +0.066 R, later ones -0.015 R; a lead, not a finding), the
daily return file behind the portfolio card, and the break-even cost.

Results: 5 of 8 claims hold (c1, c2, c3, c5, c8). Point in time, 2016 to 2026: 4,939 trades, +0.015 R per trade, 95%
interval -0.009 to +0.039; break-even 4.4 bps per side; deflated Sharpe ratio 0.53 for the base variant and 0.64 for
the best of 24. The first version's window ranks at the 98.7% point of all 60-session windows.

## Dollar amounts no longer read as math

Jupyter and GitHub's notebook viewer read two dollar amounts in the same paragraph as the two ends of a formula,
so the words between them came out in math italics with the spaces gone. `tools/make_notebook.py` now writes each
amount with an escaped sign (`\$`), leaving code and any paragraph with real math alone. Only the markdown text
changed; the code cells and their outputs are the ones already executed, and `--check` still passes.
