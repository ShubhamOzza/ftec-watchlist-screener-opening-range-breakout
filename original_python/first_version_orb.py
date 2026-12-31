# =============================================================================
# Intraday Momentum: Opening Range Breakout Screener and Back-Test
# =============================================================================
# Purpose:
#   1) Screen a candidate universe of U.S. equities down to a daily watchlist
#      using objective liquidity and volatility criteria.
#   2) Back-test a 15-minute Opening Range Breakout (ORB) day trading strategy
#      on the watchlist, with close-confirmed entries, fixed stop loss, a 2:1
#      reward-to-risk target, and an end-of-day time stop.
#   3) Report institutional-grade performance statistics and save charts.
#
# Data: Yahoo Finance via the yfinance package.
#   pip install yfinance pandas numpy matplotlib
#
# Note: Yahoo Finance limits 15-minute history to roughly the last 60 days,
# so the intraday back-test window is constrained accordingly. Daily data for
# the screener uses a full year.
# =============================================================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
CANDIDATES = [  # Liquid, actively traded U.S. names across major sectors
    "NVDA", "AMD", "TSLA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "NFLX",
    "AVGO", "PLTR", "COIN", "MARA", "SOFI", "SMCI", "MSTR", "ARM", "MU",
    "INTC", "QCOM", "UBER", "SHOP", "CRWD", "JPM", "XOM", "F", "DIS",
    "BABA", "NIO", "RBLX",
]

# Screener thresholds
PRICE_MIN, PRICE_MAX = 20.0, 500.0   # avoid penny stock noise and huge lot sizes
DOLLAR_VOL_MIN_M = 500.0             # 20-day average dollar volume, in $ millions
ATR_PCT_MIN = 2.0                    # 14-day ATR as % of price (intraday range)
WATCHLIST_SIZE = 8                   # number of names to monitor each day

# Strategy parameters
EQUITY_START = 100_000.0             # starting account equity in USD
RISK_FRAC = 0.01                     # risk 1% of current equity per trade
REWARD_RISK = 2.0                    # profit target at 2R (2:1 reward-to-risk)
OR_MIN_PCT = 0.002                   # opening range must be >= 0.2% of price
OR_MAX_ATR = 0.75                    # opening range must be <= 0.75 x daily ATR
RVOL_MIN = 1.05                      # relative volume filter (vs 20-day average)
SLIPPAGE_PCT = 0.0002                # 2 bps per side for slippage and commissions

# -----------------------------------------------------------------------------
# Part 1: Daily watchlist screener
# -----------------------------------------------------------------------------
print("Downloading 1 year of daily data for the candidate universe...")
daily = yf.download(CANDIDATES, period="1y", interval="1d",
                    auto_adjust=True, progress=False)
close, high, low, volume = daily["Close"], daily["High"], daily["Low"], daily["Volume"]


def atr_percent(tk, n=14):
    """14-day Average True Range expressed as a percentage of the last close."""
    tr = pd.concat([(high[tk] - low[tk]),
                    (high[tk] - close[tk].shift()).abs(),
                    (low[tk] - close[tk].shift()).abs()], axis=1).max(axis=1)
    return (tr.rolling(n).mean().iloc[-1] / close[tk].iloc[-1]) * 100


rows = []
for tk in CANDIDATES:
    px = close[tk].dropna()
    adv_shares = volume[tk].rolling(20).mean().iloc[-1]     # 20-day avg volume
    rows.append({
        "Ticker": tk,
        "Price": px.iloc[-1],
        "DollarVol_M": adv_shares * px.iloc[-1] / 1e6,      # $ millions per day
        "ATR_pct": atr_percent(tk),
    })
screen = pd.DataFrame(rows)

# Apply the three hard filters, then rank survivors by a composite score that
# weights liquidity and tradable range equally.
passed = screen[(screen["Price"].between(PRICE_MIN, PRICE_MAX))
                & (screen["DollarVol_M"] > DOLLAR_VOL_MIN_M)
                & (screen["ATR_pct"] > ATR_PCT_MIN)].copy()
passed["Score"] = (passed["DollarVol_M"].rank(pct=True) * 0.5
                   + passed["ATR_pct"].rank(pct=True) * 0.5)
passed = passed.sort_values("Score", ascending=False)
watchlist = passed.head(WATCHLIST_SIZE)["Ticker"].tolist()

print("\n=== Watchlist Screener Results ===")
print(passed.round(2).to_string(index=False))
print("\nSelected watchlist:", ", ".join(watchlist))

# -----------------------------------------------------------------------------
# Part 2: Intraday data for the watchlist
# -----------------------------------------------------------------------------
print("\nDownloading 60 days of 15-minute bars for the watchlist...")
intra = yf.download(watchlist, period="60d", interval="15m",
                    auto_adjust=True, progress=False)

# -----------------------------------------------------------------------------
# Part 3: Opening Range Breakout back-test engine
# -----------------------------------------------------------------------------
def backtest_orb(tk):
    """Run the ORB strategy on one ticker. Returns a list of trade dicts.

    Rules (regular session 09:30 to 15:45 ET, 15-minute bars):
      - The first bar of the day (09:30-09:45) defines the opening range.
      - Tradeability filters: the range must be at least 0.2% of price and no
        more than 0.75x the 14-day ATR, and the day must trade at least 1.05x
        its 20-day average volume (a participation catalyst).
      - Long entry on the first bar CLOSE above the range high; symmetric
        short on a close below the range low.
      - Stop loss at the opposite side of the opening range; profit target at
        2R; any open position is flattened at 15:45 (no overnight risk).
    """
    df = pd.DataFrame({c: intra[c][tk]
                       for c in ["Open", "High", "Low", "Close", "Volume"]}).dropna()

    # Daily reference series used by the filters
    adv20 = volume[tk].rolling(20).mean()
    tr = pd.concat([(high[tk] - low[tk]),
                    (high[tk] - close[tk].shift()).abs(),
                    (low[tk] - close[tk].shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    trades = []
    for day, g in df.groupby(df.index.date):
        g = g.between_time("09:30", "15:45")
        if len(g) < 10:
            continue
        d = pd.Timestamp(day)
        atr_d, adv_d = atr14.get(d, np.nan), adv20.get(d, np.nan)
        if np.isnan(atr_d) or np.isnan(adv_d):
            continue

        or_bar = g.iloc[0]                       # 09:30-09:45 opening range bar
        orh, orl = or_bar["High"], or_bar["Low"]
        or_range = orh - orl
        px = or_bar["Close"]

        # Tradeability filters
        if or_range < px * OR_MIN_PCT:           # range too tight: pure noise
            continue
        if or_range > OR_MAX_ATR * atr_d:        # range too wide: poor R payoff
            continue
        if g["Volume"].sum() < RVOL_MIN * adv_d:  # no relative volume catalyst
            continue

        rest = g.iloc[1:]
        side = entry = stop = target = exit_px = None
        for t, b in rest.iterrows():
            if side is None:                     # waiting for a confirmed break
                if b["Close"] > orh:
                    side, entry, stop = +1, b["Close"] * (1 + SLIPPAGE_PCT), orl
                    target = entry + REWARD_RISK * (entry - stop)
                elif b["Close"] < orl:
                    side, entry, stop = -1, b["Close"] * (1 - SLIPPAGE_PCT), orh
                    target = entry - REWARD_RISK * (stop - entry)
            elif side == +1:                     # manage open long
                if b["Low"] <= stop:
                    exit_px = stop * (1 - SLIPPAGE_PCT); break
                if b["High"] >= target:
                    exit_px = target * (1 - SLIPPAGE_PCT); break
            else:                                # manage open short
                if b["High"] >= stop:
                    exit_px = stop * (1 + SLIPPAGE_PCT); break
                if b["Low"] <= target:
                    exit_px = target * (1 + SLIPPAGE_PCT); break

        if side is None:
            continue
        if exit_px is None:                      # time stop: flatten at 15:45
            exit_px = rest.iloc[-1]["Close"] * (1 - side * SLIPPAGE_PCT)

        risk_ps = abs(entry - stop)              # dollars of risk per share
        r_mult = side * (exit_px - entry) / risk_ps
        trades.append({"Ticker": tk, "Date": str(day),
                       "Side": "Long" if side > 0 else "Short",
                       "Entry": round(entry, 2), "Stop": round(stop, 2),
                       "Target": round(target, 2), "Exit": round(exit_px, 2),
                       "R": round(r_mult, 3)})
    return trades


trades = []
for tk in watchlist:
    trades += backtest_orb(tk)
trades = pd.DataFrame(trades).sort_values(["Date", "Ticker"]).reset_index(drop=True)

# -----------------------------------------------------------------------------
# Part 4: Equity simulation and performance metrics
# -----------------------------------------------------------------------------
# Position sizing: risk 1% of CURRENT equity per trade, so PnL per trade is
# the R multiple times the current equity risk budget (compounding).
equity = EQUITY_START
curve, pnl_list, shares_list = [], [], []
for _, t in trades.iterrows():
    risk_budget = equity * RISK_FRAC
    pnl = t["R"] * risk_budget
    equity += pnl
    curve.append(equity)
    pnl_list.append(pnl)
trades["PnL"] = np.round(pnl_list, 2)
trades["Equity"] = np.round(curve, 2)

pnl = trades["PnL"]
wins, losses = pnl[pnl > 0], pnl[pnl < 0]
gross_profit, gross_loss = wins.sum(), -losses.sum()

# Daily equity series for drawdown and Sharpe ratio
daily_pnl = trades.groupby("Date")["PnL"].sum()
eq_daily = EQUITY_START + daily_pnl.cumsum()
running_max = eq_daily.cummax()
drawdown = (eq_daily - running_max) / running_max * 100
max_dd = drawdown.min()
ret_daily = eq_daily.pct_change().dropna()
sharpe = (ret_daily.mean() / ret_daily.std() * np.sqrt(252)
          if ret_daily.std() > 0 else np.nan)

n_days = len(daily_pnl)                 # days on which at least one trade occurred
first_day, last_day = trades["Date"].iloc[0], trades["Date"].iloc[-1]
total_ret = (eq_daily.iloc[-1] / EQUITY_START - 1) * 100

# Longest losing streak
streak = max_streak = 0
for p in pnl:
    streak = streak + 1 if p < 0 else 0
    max_streak = max(max_streak, streak)

print("\n=== Back-Test Performance Summary (60 days, 15-minute bars) ===")
print(f"Trades taken        : {len(trades)}")
print(f"Long / Short trades : {(trades['Side'] == 'Long').sum()} / "
      f"{(trades['Side'] == 'Short').sum()}")
print(f"Win rate            : {100 * (pnl > 0).mean():.1f}%")
print(f"Average R multiple  : {trades['R'].mean():.2f}R")
print(f"Average win / loss  : ${wins.mean():,.0f} / ${losses.mean():,.0f}")
print(f"Profit factor       : {gross_profit / gross_loss:.2f}")
print(f"Total net PnL       : ${pnl.sum():,.2f}")
print(f"Test window         : {first_day} to {last_day} "
      f"({n_days} days with trades)")
print(f"Total return        : {total_ret:.1f}% on ${EQUITY_START:,.0f}")
print(f"Max drawdown        : {max_dd:.1f}%")
print(f"Annualized Sharpe   : {sharpe:.2f}")
print(f"Max losing streak   : {max_streak} trades")

print("\nPnL by ticker:")
print(trades.groupby("Ticker")["PnL"].agg(Trades="count", NetPnL="sum")
      .round(0).to_string())

trades.to_csv("orb_trades.csv", index=False)

# -----------------------------------------------------------------------------
# Part 5: Charts
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Opening Range Breakout Back-Test: 8-Stock Watchlist, "
             "1% Risk per Trade", fontsize=13, fontweight="bold")

# 1) Equity curve with drawdown
ax = axes[0, 0]
x = pd.to_datetime(eq_daily.index)
ax.plot(x, eq_daily.values, color="#1f77b4", lw=2, label="Equity")
ax.fill_between(x, eq_daily.values, running_max.values,
                color="red", alpha=0.25, label="Drawdown")
ax.axhline(EQUITY_START, color="gray", ls="--", lw=1)
ax.set_title("Equity Curve ($100k start, compounding)")
ax.set_ylabel("Account equity (USD)")
ax.legend(); ax.grid(alpha=0.3)

# 2) Daily PnL bars
ax = axes[0, 1]
colors = np.where(daily_pnl.values >= 0, "#2ca02c", "#d62728")
ax.bar(x, daily_pnl.values, color=colors)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Daily Net PnL")
ax.set_ylabel("PnL (USD)"); ax.grid(alpha=0.3)

# 3) R-multiple distribution
ax = axes[1, 0]
ax.hist(trades["R"], bins=15, color="#1f77b4", edgecolor="white")
ax.axvline(0, color="red", ls="--", lw=1)
ax.set_title("Distribution of R Multiples per Trade")
ax.set_xlabel("R multiple (PnL / initial risk)"); ax.set_ylabel("Frequency")
ax.grid(alpha=0.3)

# 4) Net PnL by ticker
ax = axes[1, 1]
by_tk = trades.groupby("Ticker")["PnL"].sum().sort_values()
ax.barh(by_tk.index, by_tk.values,
        color=np.where(by_tk.values >= 0, "#2ca02c", "#d62728"))
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Net PnL by Ticker")
ax.set_xlabel("PnL (USD)"); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("orb_backtest_dashboard.png", dpi=150)
plt.show()
print("\nSaved: orb_backtest_dashboard.png, orb_trades.csv")
