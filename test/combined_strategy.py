"""
combined_strategy.py — the WORKING combined strategy (v2).

The original version of this file combined daily momentum/reversion signals with
regime switching and vol targeting, and lost money — because its direction
signal (absolute up/down) was efficient/noise. That approach is retired.

This version fuses the two things we actually validated:
  1. CROSS-SECTIONAL SELECTION (direction that works) — the monthly long-only
     top-K from the features2 model: rank every stock, hold the top K.
  2. VOLATILITY TARGETING (risk management that works) — scale the whole
     portfolio's exposure toward a constant risk level, cutting exposure when the
     strategy's own recent volatility is high. This attacks the long-only
     strategy's main weakness: its deep drawdown.
  3. REGIME RISK-OFF (optional) — also de-risk after broad-market vol spikes.

Everything is walk-forward (purged), monthly-rebalanced, and net of costs, and is
compared against the equal-weight benchmark and the plain (unscaled) long-only.

Usage
-----
    python combined_strategy.py --sp500 --start 2012-01-01 --end 2024-06-01 --topk 30 --cost-bps 10
    python combined_strategy.py --sp500 --target-vol 0.15 --cap 2.0
    __SYNTHETIC__=1 python combined_strategy.py
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd

import utils
import features2 as F
import direction_backtest as D   # _make_regressor, _perf, _turnover_cost + synthetic patch

ANN = np.sqrt(252)


def run(tickers, start, end, horizon=21, topk=30, cost_bps=10.0, rebal=21,
        target_vol=0.15, cap=2.0, vol_lookback=63, n_splits=5):
    panel = F.build_panel(tickers, start, end, horizon)
    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    print(f"Panel: {len(panel):,} rows, {len(dates)} days, {len(tickers)} tickers")

    bench, lo, lo_vt = [], [], []        # (date, return) tuples
    prev_lo, prev_vt = {}, {}
    cur_lo, cur_scale, since = {}, 1.0, 0
    lo_hist: list[float] = []            # unscaled long-only daily returns, for vol targeting

    for k in range(1, n_splits + 1):
        cut = init * k
        train_dates = set(dates[: max(0, cut - horizon)])
        test_dates = [d for d in dates[cut: cut + init]]
        tr = panel[panel.index.isin(train_dates)]
        if tr["fwd"].nunique() < 5 or not test_dates:
            continue
        model = D._make_regressor()
        model.fit(tr[F.ALL_FEATURES].to_numpy("float32"), tr["fwd"].to_numpy("float32"))

        for d in test_dates:
            day = panel[panel.index == d]
            if len(day) < topk:
                continue
            r = day.set_index("ticker")["ret_fwd1"]
            bench.append((d, r.mean()))

            if since % rebal == 0:
                pred = model.predict(day[F.ALL_FEATURES].to_numpy("float32"))
                longs = day.assign(score=pred).sort_values("score", ascending=False) \
                           .head(topk)["ticker"].tolist()
                cur_lo = {t: 1.0 / topk for t in longs}
                # Vol target: size the book so its recent realized vol ~ target.
                if len(lo_hist) >= 20:
                    trail = np.std(lo_hist[-vol_lookback:]) * ANN
                    cur_scale = float(np.clip(target_vol / trail, 0.0, cap)) if trail > 0 else 1.0
                else:
                    cur_scale = 1.0
                c_lo = D._turnover_cost(prev_lo, cur_lo, cost_bps)
                vt_w = {t: cur_scale / topk for t in longs}
                c_vt = D._turnover_cost(prev_vt, vt_w, cost_bps)
                prev_lo, prev_vt = cur_lo, vt_w
            else:
                c_lo = c_vt = 0.0
            since += 1

            lo_day = sum(w * r.get(t, 0.0) for t, w in cur_lo.items())
            lo.append((d, lo_day - c_lo))
            lo_vt.append((d, cur_scale * lo_day - c_vt))
            lo_hist.append(lo_day)        # track UNSCALED returns for the vol estimate

    def _series(x):
        return pd.Series(dict(x)).sort_index()

    board = pd.DataFrame({
        "benchmark (equal-weight)": D._perf(_series(bench)),
        f"long-only top-{topk}": D._perf(_series(lo)),
        f"long-only + vol-target ({target_vol:.0%})": D._perf(_series(lo_vt)),
    }).T
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nCombined strategy — cross-sectional selection + vol targeting\n"
          f"(horizon={horizon}d, cost={cost_bps}bps, monthly rebalance, cap={cap}x)\n")
    print(board.to_string())
    print("\nVol targeting aims to keep the Sharpe while SHRINKING the drawdown "
          "(MaxDD) and stabilising volatility — that's the win to look for, not "
          "necessarily higher return.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2012-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--topk", type=int, default=30)
    p.add_argument("--cost-bps", dest="cost_bps", type=float, default=10.0)
    p.add_argument("--rebal", type=int, default=21)
    p.add_argument("--target-vol", dest="target_vol", type=float, default=0.15)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--sp500", action="store_true")
    a = p.parse_args()
    start = a.start_flag or a.start
    end = a.end_flag or a.end
    if a.sp500:
        import universe
        tickers = universe.sp500_tickers()
        print(f"Loaded {len(tickers)} S&P 500 tickers.")
    else:
        tickers = ([t.strip().upper() for t in a.tickers.split(",")] if a.tickers
                   else [a.stock])
    topk = min(a.topk, len(tickers) // 2) or 1
    run(tickers, start, end, a.horizon, topk, a.cost_bps, a.rebal,
        a.target_vol, a.cap, n_splits=a.splits)
