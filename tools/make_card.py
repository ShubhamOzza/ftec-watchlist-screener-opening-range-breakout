"""Write reports/card.json, the portfolio card, from results.json. The thumbnail draws the point-in-time strategy's
growth of $1 against SPY from reports/daily_returns.csv, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("A morning screener and a 15-minute opening range breakout, checked without hindsight. My first version's "
        "{{results.reproduce.n_first}} trades reproduce on Alpaca bars, but with every input known at 09:45 the "
        "2016 to 2026 mean is {{results.long.t_mean_R:+.3f}} R per trade after costs, an interval that includes zero.")


def thumb() -> str:
    d = pd.read_csv(ROOT / "reports" / "daily_returns.csv", index_col=0)
    lines = []
    eqs = {c: np.log((1 + d[c]).cumprod().to_numpy()[::5]) for c in ("orb", "spy")}
    lo = min(v.min() for v in eqs.values())
    hi = max(v.max() for v in eqs.values())
    for c, col in (("spy", "#9c9c9c"), ("orb", "#257de0")):
        v = eqs[c]
        pts = " ".join(f"{20 + 280 * i / (len(v) - 1):.1f},{146 - 112 * (x - lo) / (hi - lo):.1f}"
                       for i, x in enumerate(v))
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
    return ('<svg viewBox="0 0 320 160" preserveAspectRatio="none">'
            '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
            'text-anchor="middle">ORB (BLUE) AND SPY, GROWTH OF $1, LOG</text>' + "".join(lines) + "</svg>")


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project",
            "title": "Morning Watchlist and Opening Range Breakout, Without Hindsight",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "Alpaca API", "Backtesting", "Intraday data", "Bootstrap"],
            "page": "projects/ftec-watchlist-screener-opening-range-breakout.html",
            "thumb": thumb()}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
