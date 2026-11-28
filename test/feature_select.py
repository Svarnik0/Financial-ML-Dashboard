"""
feature_select.py — does a leaner model hold up?

Compares the full 18-feature cross-sectional model against a pruned model that
keeps only the top-K features. Selection is done PER FOLD on the training data's
importances (never on test), then a fresh model is refit on just those features
— so there's no feature-selection leakage. Both are run through the same monthly
long-only top-K backtest, net of costs.

If the pruned model matches (or beats) the full one, you get a simpler, less
overfit, lower-maintenance model for the same performance — which is the point.

Usage
-----
    python feature_select.py --sp500 --start 2012-01-01 --end 2024-06-01 --topk 30 --cost-bps 10 --keep 6
    python feature_select.py --tickers AAPL,MSFT,... --keep 6
    __SYNTHETIC__=1 python feature_select.py
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd

import utils
import features2 as F
import direction_backtest as D   # reuse _make_regressor, _perf, _turnover_cost (+ synthetic patch)


def _strategy(panel, dates, feature_cols, keep, horizon, topk, cost_bps, rebal, n_splits):
    """Monthly long-only top-K backtest. If `keep` is set, select top-`keep`
    features per fold on TRAIN importances and refit. Returns (daily returns,
    Counter of how often each feature was selected)."""
    init = len(dates) // (n_splits + 1)
    rets, sel = [], Counter()
    prev, cur, since = {}, {}, 0

    for k in range(1, n_splits + 1):
        cut = init * k
        train_dates = set(dates[: max(0, cut - horizon)])
        test_dates = [d for d in dates[cut: cut + init]]
        tr = panel[panel.index.isin(train_dates)]
        if tr["fwd"].nunique() < 5 or not test_dates:
            continue

        feats = list(feature_cols)
        model = D._make_regressor()
        model.fit(tr[feats].to_numpy("float32"), tr["fwd"].to_numpy("float32"))

        if keep:
            imp = getattr(model, "feature_importances_", None)
            if imp is None:
                raise SystemExit("Pruning needs a model with feature_importances_ "
                                 "(install xgboost).")
            order = np.argsort(imp)[::-1][:keep]
            feats = [feature_cols[i] for i in order]
            sel.update(feats)
            model = D._make_regressor()                 # refit on the kept features
            model.fit(tr[feats].to_numpy("float32"), tr["fwd"].to_numpy("float32"))

        for d in test_dates:
            day = panel[panel.index == d]
            if len(day) < topk:
                continue
            r = day.set_index("ticker")["ret_fwd1"]
            if since % rebal == 0:
                pred = model.predict(day[feats].to_numpy("float32"))
                day = day.assign(score=pred).sort_values("score", ascending=False)
                cur_new = {t: 1.0 / topk for t in day.head(topk)["ticker"]}
                c = D._turnover_cost(prev, cur_new, cost_bps)
                prev, cur = cur_new, cur_new
            else:
                c = 0.0
            since += 1
            rets.append((d, sum(w * r.get(t, 0.0) for t, w in cur.items()) - c))

    return pd.Series(dict(rets)).sort_index(), sel


def run(tickers, start, end, horizon=21, topk=30, cost_bps=10.0, rebal=21,
        keep=6, n_splits=5):
    panel = F.build_panel(tickers, start, end, horizon)
    dates = np.array(sorted(panel.index.unique()))
    print(f"Panel: {len(panel):,} rows, {len(dates)} days, {len(F.ALL_FEATURES)} features")

    full, _ = _strategy(panel, dates, F.ALL_FEATURES, None,
                        horizon, topk, cost_bps, rebal, n_splits)
    pruned, sel = _strategy(panel, dates, F.ALL_FEATURES, keep,
                           horizon, topk, cost_bps, rebal, n_splits)

    board = pd.DataFrame({
        f"full model ({len(F.ALL_FEATURES)} features)": D._perf(full),
        f"pruned model (top-{keep} per fold)": D._perf(pruned),
    }).T
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nFull vs pruned — monthly long-only top-{topk}, {cost_bps}bps\n")
    print(board.to_string())

    print(f"\nFeatures chosen (out of {n_splits} folds):")
    for feat, cnt in sel.most_common():
        print(f"  {feat:16s} {cnt}/{n_splits}")
    print("\nIf pruned ~ full, the leaner model is the keeper: simpler and less overfit.")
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
    p.add_argument("--keep", type=int, default=6)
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
    run(tickers, start, end, a.horizon, topk, a.cost_bps, a.rebal, a.keep, a.splits)
