# How should a day trader pick the stocks to watch each morning, and does a 15-minute opening range breakout on them make money?

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asked: "You are a day trader. How do you find a group of
stocks to monitor every day? Back-test a day trading strategy using your criteria. Explain your strategy in detail."
My submission screened 30 liquid US stocks on price, dollar volume and ATR, kept the top eight, and traded a 15-minute
opening range breakout on them. Over 60 sessions of Yahoo data it turned $100,000
into $123,919. This repository rebuilds it after submission on eleven years of
Alpaca bars and checks whether the result holds when every input is one a trader could have known at 09:45.

Full write-up with every table and chart: [`notebooks/Watchlist_Screener_ORB.ipynb`](notebooks/Watchlist_Screener_ORB.ipynb)
(project page: [shubhamozza.github.io/ftec-watchlist-screener-opening-range-breakout](https://shubhamozza.github.io/ftec-watchlist-screener-opening-range-breakout/)).

## The story in one minute

1. Run on Alpaca daily bars for 2026-08-10, the screener picks
   AAPL, AMD, AMZN, ARM, INTC, NVDA, PLTR, TSLA, the same eight stocks my first version picked.
2. Before the volume filter, the trading engine finds all 54 of my first
   version's trades on the same side, with R matching to a correlation of 0.9998. After
   it, 44 remain; the other 10 sit just under the threshold,
   because Alpaca's daily volume includes extended hours.
3. My first version used three inputs from later in the day: the whole day's volume, ATR and
   average volume that include the trading day, and a watchlist chosen with the last day's numbers. With all three
   fixed, the same 60 sessions give -0.064 R per trade instead of
   +0.396, and -6.6% on the account instead of the
   +18.8% that the first version's rules make on the same Alpaca bars. The whole-day volume filter alone accounts for most of the fall.
4. Over 2016 to 2026 the point-in-time rule takes 4,939 trades and averages
   +0.015 R after 2 bps per side (95% day-clustered interval -0.009 to
   +0.039). Its Sharpe ratio is 0.36; SPY's is
   0.76.
5. Before costs a trade makes 8.8 bps, so the rule breaks even at
   4.4 bps per side. At 5 bps the eleven years end at
   -55.1%.
6. The breakout side does beat a coin flip with the same entries and exits (only
   0.2% of draws do as well), but the screener does not pick stocks where the rule
   works better, and none of 24 variants survives the deflated Sharpe ratio (base 0.53, best
   0.64).
7. My first version's +23.9% sits at the 98.7%
   point of all 60-session windows: a lucky window, helped by a filter that looked ahead.

## How the stocks are picked

Each morning, from daily bars through the prior close: keep stocks priced $20
to $500, with 20-day average dollar volume above
$500M and 14-day ATR above
2% of price. Rank the survivors by the average of their dollar-volume
and ATR percentile ranks, and watch the top 8.

![The screener on the first version's last day](figures/fig1_screener.png)

## The strategy

The 09:30 bar sets the opening range. Skip the day if the range is under
0.2% of price, over 0.75 times the
ATR, or if the opening bar's volume is under 1.05 times its 20-day average. Enter
at the close of the first bar that closes outside the range, stop at the other side, target at
2 R, close anything open at the last bar. Risk
1% of equity per trade.

![One trade](figures/fig2_example_trade.png)

## Results

Reproduction, first version's window (2026-05-14 to 2026-08-10):

| Measure | First version (Yahoo) | Rerun (Alpaca) |
|---|---|---|
| Trades | 54 | 44 |
| Win rate | 68.5% | 70.5% |
| Mean R | 0.401 | 0.396 |
| Return on $100,000 | 23.9% | 18.8% |

The three look-ahead inputs, fixed one at a time and together, on the same 60 sessions:

| Variant | Trades | Win rate | Mean R | Return | Stocks |
|---|---|---|---|---|---|
| first version (all three look-ahead inputs) | 44 | 70.5% | 0.396 | 18.8% | 7 |
| fix L1 only (opening-bar volume) | 106 | 47.2% | -0.036 | -3.9% | 8 |
| fix L2 only (prior-day ATR and volume) | 41 | 68.3% | 0.348 | 15.1% | 7 |
| fix L3 only (watchlist each morning) | 41 | 61.0% | 0.246 | 10.5% | 11 |
| all three fixed (point in time) | 103 | 47.6% | -0.064 | -6.6% | 13 |

![Look-ahead ladder](figures/fig3_lookahead.png)

Eleven years, point in time:

| Period | Trades | Win rate | Mean R | 95% CI low | 95% CI high | Return | Sharpe | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| history (2016-01-04 to 2024-12-31) | 3,977 | 49.0% | 0.016 | -0.012 | 0.043 | 58.9% | 0.37 | -27.0% |
| recent (2025-01-02 to 2026-12-30) | 962 | 49.7% | 0.011 | -0.039 | 0.062 | 7.4% | 0.29 | -29.0% |

![Growth of $1](figures/fig4_equity.png)

| Cost per side (bps) | Trades | Mean R | Mean return per trade (%) | Return | Sharpe |
|---|---|---|---|---|---|
| 2 | 4,939 | 0.015 | 0.048 | 70.8% | 0.36 |
| 5 | 4,939 | -0.013 | -0.010 | -55.1% | -0.31 |
| 10 | 4,939 | -0.058 | -0.112 | -95.2% | -1.45 |

![Mean R by year](figures/fig5_by_year.png)

![Coin-flip side](figures/fig6_random_side.png)

![Every 60-session window](figures/fig7_rolling60.png)

![The 24-variant grid](figures/fig8_grid.png)

## Claims registered before the analysis

| Claim | Statement | Result |
|---|---|---|
| c1 | Rerunning the first version's rules on Alpaca bars over its window, with its eight stocks, finds at least 80% of its 54 trades (same stock, day and side). | holds |
| c2 | The screener run on Alpaca daily bars as of 2026-08-10 picks the same eight stocks as the first version. | holds |
| c3 | Fixing the three look-ahead problems lowers the mean net R per trade on the first version's 60-session window. | holds |
| c4 | On the long sample with point-in-time rules, the mean net R per trade is above zero, and the 95% day-clustered bootstrap interval excludes zero. | fails |
| c5 | The breakout side beats a coin-flip side with the same entries and exits; its mean R is above the 95th percentile of the random-direction draws. | holds |
| c6 | The screener adds value; trades on that morning's watchlist earn a higher mean net R than trades on candidates left off it, and the bootstrap interval of the difference excludes zero. | fails |
| c7 | The base variant's deflated Sharpe ratio across the 24-variant grid is above 0.95. | fails |
| c8 | The first version's 60-session return is above the 90th percentile of rolling 60-session returns of the point-in-time strategy over 2016-2026. | holds |

c1 to c3 were not blind: I had my first version's results. The splits by exit type and entry time in the notebook were
added after the main results and are labelled as such.

## Data and method

Alpaca market data API v2, consolidated (SIP) feed: 1,882,483 regular-session 15-minute bars for 30
stocks from 2016-01-04 to 2026-12-30, daily bars split-adjusted and raw, SPY daily bars
and the trading calendar. The keys are read from environment variables and the bars are cached in `data/`, which is not
committed. Intervals resample whole days (10,000 draws) because trades on one day move
together. The deflated Sharpe ratio follows Bailey and Lopez de Prado (2014), Eq. 2. The coin-flip baseline is
simulated (1,000 draws) and labelled as such. There is no fitted model, so there
is no model card.

Limits. The 30 candidates were written down in 2026 and lean towards stocks that became famous, so even the
point-in-time results carry selection bias. Fills are at bar prices with a flat cost, not at quotes.

## References

* Bailey, D. H., and Lopez de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest
  overfitting and non-normality. Journal of Portfolio Management, 40(5).
* Zarattini, C., Barbon, A., and Aziz, A. (2024). A profitable day trading strategy for the U.S. equity market. Swiss
  Finance Institute Research Paper 24-98.
* FTEC 6V96 course notes, Algo Trading Model: day trading and win-rate arithmetic.

## Reproduce

```bash
pip install -r requirements.txt
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...
PYTHONPATH=src python -m orb.data       # downloads and caches the bars (about 50 minutes)
PYTHONPATH=src python -m orb.run_all    # writes reports/results.json, the CSV files and the figures
python tools/make_targets.py            # paper/targets.json from the first version's saved trades
python tools/render.py                  # writes README.md and docs/index.html
python tools/make_notebook.py           # writes the notebook; then run it with jupyter nbconvert --execute
python tools/make_card.py
pytest -q
```

## Files

[notebooks/Watchlist_Screener_ORB.ipynb](notebooks/Watchlist_Screener_ORB.ipynb) walks through every step.
[HISTORY.md](HISTORY.md) is the log and [docs/proposal.md](docs/proposal.md) the plan written before the analysis.
[original_python/](original_python/) holds my first version unchanged, with the trades file it saved. The course brief
is kept locally and not published.
