"""Write paper/targets.json: the numbers my submitted script saved, and the outside sources this project cites.

The first version's trades file is in original_python/. Everything below is read
from it; nothing is typed in. Run once from the project root: python tools/make_targets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    t = pd.read_csv(ROOT / "original_python" / "first_version_orb_trades.csv")
    start = 100000.0
    out = {
        "first_version": {
            "source": "first_version_orb_trades.csv, saved by my submitted script (Yahoo Finance data)",
            "n_trades": int(len(t)),
            "n_long": int((t["Side"] == "Long").sum()),
            "n_short": int((t["Side"] == "Short").sum()),
            "first_date": str(t["Date"].min()),
            "last_date": str(t["Date"].max()),
            "n_days_traded": int(t["Date"].nunique()),
            "tickers": sorted(t["Ticker"].unique().tolist()),
            "final_equity": float(t["Equity"].iloc[-1]),
            "total_return": float(t["Equity"].iloc[-1] / start - 1),
            "win_rate": float((t["PnL"] > 0).mean()),
            "mean_R": float(t["R"].mean()),
            "n_target": int((t["R"] >= 1.95).sum()),
            "n_stop": int((t["R"] <= -0.95).sum()),
        },
        "sources": {
            "dsr": {"cite": "Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for "
                            "Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio Management "
                            "40(5). SSRN 2460551.", "equation": 2, "page": 8,
                    "local": "Natural language Processing course readings, Lopez_De_Prado folder"},
            "orb_paper": {"cite": "Zarattini, C., Barbon, A. and Aziz, A. (2024). A Profitable Day Trading Strategy "
                                  "for the U.S. Equity Market. Swiss Finance Institute Research Paper 24-98.",
                          "url": "https://ideas.repec.org/p/chf/rpseri/rp2498.html",
                          "note": "5-minute opening range breakout on stocks in play; relative volume is the first "
                                  "5 minutes' volume over its average in the same window on the prior 14 days"},
            "course": {"cite": "FTEC 6V96 Algo Trading Model notes (AT_1): day trading, win rate and take-profit "
                               "arithmetic", "local": "Amir/Algo Trading Model/AT_1.docx"},
        },
    }
    p = ROOT / "paper" / "targets.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    json.dump(out["first_version"], sys.stdout, indent=1)


if __name__ == "__main__":
    main()
