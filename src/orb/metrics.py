"""Performance numbers, the day-clustered bootstrap and the deflated Sharpe ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def trade_stats(r: pd.Series) -> dict:
    """Win rate, mean R, profit factor in R and the longest run of losing trades."""
    r = pd.Series(r, dtype=float)
    wins, losses = r[r > 0], r[r < 0]
    streak = best = 0
    for x in r:
        streak = streak + 1 if x < 0 else 0
        best = max(best, streak)
    return {"n": int(len(r)), "win_rate": float((r > 0).mean()) if len(r) else np.nan,
            "mean_R": float(r.mean()) if len(r) else np.nan,
            "median_R": float(r.median()) if len(r) else np.nan,
            "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
            "max_losing_streak": int(best)}


def equity_stats(daily: pd.Series, periods: int = 252) -> dict:
    """Total return, max drawdown and Sharpe from daily returns (compounded). Zero days count as days."""
    eq = (1 + daily).cumprod()
    dd = eq / eq.cummax() - 1
    sd = daily.std(ddof=1)
    traded = daily[daily != 0]
    sd_t = traded.std(ddof=1)
    return {"days": int(len(daily)), "days_traded": int((daily != 0).sum()),
            "total_return": float(eq.iloc[-1] - 1) if len(eq) else np.nan,
            "max_drawdown": float(dd.min()) if len(dd) else np.nan,
            "sharpe": float(daily.mean() / sd * np.sqrt(periods)) if sd > 0 else np.nan,
            "sharpe_traded_days_only": float(traded.mean() / sd_t * np.sqrt(periods)) if sd_t > 0 else np.nan}


def cluster_bootstrap_mean(values: pd.Series, clusters: pd.Series, draws: int, seed: int) -> tuple[float, float]:
    """95% interval of the mean of `values` when whole clusters (days) are resampled with replacement."""
    df = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)})
    g = df.groupby("c")["v"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    k = len(g)
    means = np.empty(draws)
    for i in range(0, draws, 500):
        idx = rng.integers(0, k, size=(min(500, draws - i), k))
        means[i:i + idx.shape[0]] = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def cluster_bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, draws: int, seed: int) -> tuple[float, float]:
    """95% interval of mean(a.R) - mean(b.R), resampling days (the same days for both groups)."""
    days = np.array(sorted(set(a["date"]) | set(b["date"])))
    pos = {d: i for i, d in enumerate(days)}
    k = len(days)

    def sums(t):
        s, n = np.zeros(k), np.zeros(k)
        g = t.groupby("date")["R"].agg(["sum", "count"])
        ix = np.array([pos[d] for d in g.index])
        s[ix], n[ix] = g["sum"].to_numpy(), g["count"].to_numpy()
        return s, n

    sa, na = sums(a)
    sb, nb = sums(b)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(0, draws, 500):
        idx = rng.integers(0, k, size=(min(500, draws - i), k))
        out[i:i + idx.shape[0]] = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def deflated_sharpe(daily: pd.Series, trial_sharpes: np.ndarray) -> dict:
    """Bailey and Lopez de Prado (2014), Eq. 2. All Sharpe ratios in per-day units (not annualized).

    SR0 = sqrt(V[SR_n]) * ((1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N e))), g = Euler-Mascheroni constant.
    DSR = Z((SR - SR0) * sqrt(T - 1) / sqrt(1 - skew * SR + (kurt - 1) / 4 * SR^2)), kurt is plain (not excess).
    """
    emc = 0.5772156649
    x = np.asarray(daily, float)
    sr = x.mean() / x.std(ddof=1)
    n = len(trial_sharpes)
    v = np.var(trial_sharpes, ddof=1)
    sr0 = np.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / n) + emc * stats.norm.ppf(1 - 1 / (n * np.e)))
    skew = stats.skew(x)
    kurt = stats.kurtosis(x, fisher=False)
    t = len(x)
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return {"sr_daily": float(sr), "sr0_daily": float(sr0), "n_trials": int(n), "skew": float(skew),
            "kurtosis": float(kurt), "T": int(t), "dsr": float(stats.norm.cdf(z))}
