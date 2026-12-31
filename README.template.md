# How should a day trader pick the stocks to watch each morning, and does a 15-minute opening range breakout on them make money?

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asked: "You are a day trader. How do you find a group of
stocks to monitor every day? Back-test a day trading strategy using your criteria. Explain your strategy in detail."
My submission screened 30 liquid US stocks on price, dollar volume and ATR, kept the top eight, and traded a 15-minute
opening range breakout on them. Over {{results.prose.first_window_sessions}} sessions of Yahoo data it turned $100,000
into ${{targets.first_version.final_equity:,.0f}}. This repository rebuilds it after submission on eleven years of
Alpaca bars and checks whether the result holds when every input is one a trader could have known at 09:45.

Full write-up with every table and chart: [`notebooks/Watchlist_Screener_ORB.ipynb`](notebooks/Watchlist_Screener_ORB.ipynb)
(project page: [shubhamozza.github.io/ftec-watchlist-screener-opening-range-breakout](https://shubhamozza.github.io/ftec-watchlist-screener-opening-range-breakout/)).

## The story in one minute

1. Run on Alpaca daily bars for {{results.reproduce.window_end}}, the screener picks
   {{results.prose.watchlist}}, {{results.reproduce.screener_same?the same eight stocks my first version picked|not the list my first version picked}}.
2. Before the volume filter, the trading engine finds all {{results.reproduce.n_engine_found}} of my first
   version's trades on the same side, with R matching to a correlation of {{results.reproduce.r_corr_engine:.4f}}. After
   it, {{results.reproduce.n_found}} remain; the other {{results.reproduce.n_missing}} sit just under the threshold,
   because Alpaca's daily volume includes extended hours.
3. My first version used three inputs from later in the day: the whole day's volume, ATR and
   average volume that include the trading day, and a watchlist chosen with the last day's numbers. With all three
   fixed, the same 60 sessions give {{results.ladder.pit_mean_R:+.3f}} R per trade instead of
   {{results.ladder.first_mean_R:+.3f}}, and {{results.ladder.pit_return:+.1%}} on the account instead of the
   {{results.ladder.first_return:+.1%}} that the first version's rules make on the same Alpaca bars. The whole-day volume filter alone accounts for most of the fall.
4. Over 2016 to 2026 the point-in-time rule takes {{results.long.t_n:,}} trades and averages
   {{results.long.t_mean_R:+.3f}} R after 2 bps per side (95% day-clustered interval {{results.long.ci_lo:+.3f}} to
   {{results.long.ci_hi:+.3f}}). Its Sharpe ratio is {{results.long.uncapped.sharpe:.2f}}; SPY's is
   {{results.long.spy.sharpe:.2f}}.
5. Before costs a trade makes {{results.long.gross_mean_ret_bps:.1f}} bps, so the rule breaks even at
   {{results.long.breakeven_cost_bps_per_side:.1f}} bps per side. At 5 bps the eleven years end at
   {{results.long.return_by_cost.bps5:+.1%}}.
6. The breakout side does beat a coin flip with the same entries and exits (only
   {{results.random.share_above_actual:.1%}} of draws do as well), but the screener does not pick stocks where the rule
   works better, and none of 24 variants survives the deflated Sharpe ratio (base {{results.grid.base.dsr:.2f}}, best
   {{results.grid.best.dsr:.2f}}).
7. My first version's {{targets.first_version.total_return:+.1%}} sits at the {{results.rolling.percentile_first:.1%}}
   point of all 60-session windows: a lucky window, helped by a filter that looked ahead.

## How the stocks are picked

Each morning, from daily bars through the prior close: keep stocks priced ${{config.first_version.screener.price_min:.0f}}
to ${{config.first_version.screener.price_max:.0f}}, with 20-day average dollar volume above
${{config.first_version.screener.dollar_volume_min_musd:.0f}}M and 14-day ATR above
{{config.first_version.screener.atr_pct_min:.0f}}% of price. Rank the survivors by the average of their dollar-volume
and ATR percentile ranks, and watch the top {{config.first_version.screener.watchlist_size}}.

![The screener on the first version's last day](figures/fig1_screener.png)

## The strategy

The 09:30 bar sets the opening range. Skip the day if the range is under
{{config.first_version.strategy.or_min_pct:.1%}} of price, over {{config.first_version.strategy.or_max_atr}} times the
ATR, or if the opening bar's volume is under {{config.first_version.strategy.rvol_min}} times its 20-day average. Enter
at the close of the first bar that closes outside the range, stop at the other side, target at
{{config.first_version.strategy.reward_risk:.0f}} R, close anything open at the last bar. Risk
{{config.first_version.strategy.risk_fraction:.0%}} of equity per trade.

![One trade](figures/fig2_example_trade.png)

## Results

Reproduction, first version's window ({{results.reproduce.window_start}} to {{results.reproduce.window_end}}):

{{table:first_vs_rerun}}

The three look-ahead inputs, fixed one at a time and together, on the same 60 sessions:

{{table:ladder}}

![Look-ahead ladder](figures/fig3_lookahead.png)

Eleven years, point in time:

{{table:periods}}

![Growth of $1](figures/fig4_equity.png)

{{table:costs}}

![Mean R by year](figures/fig5_by_year.png)

![Coin-flip side](figures/fig6_random_side.png)

![Every 60-session window](figures/fig7_rolling60.png)

![The 24-variant grid](figures/fig8_grid.png)

## Claims registered before the analysis

{{table:claims}}

c1 to c3 were not blind: I had my first version's results. The splits by exit type and entry time in the notebook were
added after the main results and are labelled as such.

## Data and method

Alpaca market data API v2, consolidated (SIP) feed: {{results.data.n_bars:,}} regular-session 15-minute bars for 30
stocks from {{results.data.first_day}} to {{results.data.last_day}}, daily bars split-adjusted and raw, SPY daily bars
and the trading calendar. The keys are read from environment variables and the bars are cached in `data/`, which is not
committed. Intervals resample whole days ({{config.extension.bootstrap.draws:,}} draws) because trades on one day move
together. The deflated Sharpe ratio follows Bailey and Lopez de Prado (2014), Eq. 2. The coin-flip baseline is
simulated ({{config.extension.random_direction.draws:,}} draws) and labelled as such. There is no fitted model, so there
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
