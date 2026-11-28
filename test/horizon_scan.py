"""
horizon_scan.py — is direction more predictable over longer horizons?

Daily direction is ~efficient. Weekly/monthly direction is marginally less so
(slow-moving drift, momentum, mean-reversion show up over longer windows). This
sweeps the prediction horizon and reports, for each, the walk-forward
directional edge over the base rate. If the edge trends positive as the horizon
grows, that's your signal to trade at that frequency instead of daily.

Pools several tickers (bigger, harder test) and purges the label overlap.

Usage
-----
    python horizon_scan.py --tickers AAPL,MSFT,GOOGL,AMZN,JPM,XOM,JNJ,PG,KO,WMT --start 2015-01-01 --end 2024-06-01
    python horizon_scan.py AAPL 2015-01-01 2024-06-01
    __SYNTHETIC__=1 python horizon_scan.py
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score

import utils

HORIZONS = [1, 5, 10, 20]


def _fake(stock, start, end):
    n = 1500
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    s = abs(hash(stock)) % 1000
    rng = np.random.default_rng(s)
    # Add slow momentum so longer horizons are a touch more predictable.
    drift = np.cumsum(rng.normal(0, 0.02, n))
    steps = 0.1 * np.sin(np.arange(n) / 40) + rng.normal(0, 1, n)
    close = 100 + np.cumsum(steps) + drift
    return pd.DataFrame({
        "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, n).astype(float),
    }, index=idx)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


def _make_classifier():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.8, random_state=10,
                             n_jobs=-1, eval_metric="logloss")
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, max_depth=4,
                                              learning_rate=0.03, random_state=10)


def _pooled_dir_frame(tickers, start, end, horizon):
    """Date-indexed features + direction label at `horizon`, pooled over tickers."""
    frames = []
    for tk in tickers:
        try:
            data = utils.download_prices(tk, start, end)
            df = utils.add_indicators(data).copy()
            df["fwd"] = df["Close"].pct_change(horizon).shift(-horizon)
            df["dir"] = (df["fwd"] > 0).astype("float")
            df = df.dropna(subset=utils.FEATURE_COLUMNS + ["dir"])
            df = df[utils.FEATURE_COLUMNS + ["dir"]]
            frames.append(df)
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})")
    return pd.concat(frames).sort_index() if frames else None


def run(tickers, start, end, n_splits=5):
    rows = []
    for h in HORIZONS:
        pooled = _pooled_dir_frame(tickers, start, end, h)
        if pooled is None:
            continue
        dates = np.array(sorted(pooled.index.unique()))
        init = len(dates) // (n_splits + 1)
        edges = []
        for k in range(1, n_splits + 1):
            cut = init * k
            test_dates = set(dates[cut: cut + init])
            train_dates = set(dates[: max(0, cut - h)])          # purge = horizon
            tr = pooled[pooled.index.isin(train_dates)]
            te = pooled[pooled.index.isin(test_dates)]
            if te.empty or tr["dir"].nunique() < 2:
                continue
            clf = _make_classifier()
            clf.fit(tr[utils.FEATURE_COLUMNS].to_numpy("float32"),
                    tr["dir"].astype(int).to_numpy())
            pred = clf.predict(te[utils.FEATURE_COLUMNS].to_numpy("float32"))
            yte = te["dir"].astype(int).to_numpy()
            base = max(np.mean(yte == 0), np.mean(yte == 1))
            edges.append(accuracy_score(yte, pred) - base)
        rows.append({"horizon_days": h, "mean_edge": np.mean(edges),
                     "std_edge": np.std(edges), "folds": len(edges)})

    board = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nHorizon scan ({len(tickers)} tickers, {start}->{end})\n")
    print(board.to_string(index=False))
    print("\nLook for mean_edge trending positive as horizon grows — that's where "
          "direction becomes (slightly) predictable. Still near 0 => efficient there too.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2015-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--splits", type=int, default=5)
    a = p.parse_args()
    start = a.start_flag or a.start
    end = a.end_flag or a.end
    tickers = ([t.strip().upper() for t in a.tickers.split(",")] if a.tickers
               else [a.stock])
    run(tickers, start, end, a.splits)
