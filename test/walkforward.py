"""
walkforward.py — walk-forward (rolling-origin) validation.

Why this exists
---------------
A single 80/20 split tests each model on ONE short window, so the ranking can be
luck. Walk-forward instead slides the split forward across the series: train on a
block, test on the next, roll on, repeat. You get a metric PER FOLD, so you can
report mean +/- std and see whether a model BEATS THE BASELINE RELIABLY or just
got one good split. This is the evaluation discipline the papers were missing.

Usage
-----
    python walkforward.py                 # trees only (fast), real data
    python walkforward.py --deep          # also CNN / Transformer / CNN-LSTM (slow)
    python walkforward.py --splits 6 AAPL 2018-01-01 2024-06-01
    __SYNTHETIC__=1 python walkforward.py # offline smoke test

Each fold: scalers are fit on that fold's TRAIN slice only (no leakage), a FRESH
model is trained, and we score next-day-return RMSE + directional accuracy
against the naive no-change baseline on the same fold.
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

import utils


# --------------------------------------------------------------------------- #
# Optional synthetic data for offline testing
# --------------------------------------------------------------------------- #
def _fake(stock, start, end):
    n = 900
    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 150 + np.cumsum(rng.normal(0, 1.2, n))
    return pd.DataFrame({
        "Open": close + rng.normal(0, .5, n), "High": close + np.abs(rng.normal(0, 1, n)),
        "Low": close - np.abs(rng.normal(0, 1, n)), "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, n).astype(float),
    }, index=idx)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


# --------------------------------------------------------------------------- #
# Fold evaluators
# --------------------------------------------------------------------------- #
def _fold_metrics(y_true_ret, y_pred_ret):
    m = utils.regression_metrics(y_true_ret, y_pred_ret)
    base_rmse = float(np.sqrt(np.mean(np.square(y_true_ret))))  # predict 0
    m["beats_base"] = m["RMSE"] < base_rmse
    return m, base_rmse


def walk_forward_tree(data, kind, n_splits):
    X, y, _ = utils.make_tabular(data)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    from model_trees import _make_regressor
    rmse, dacc, wins = [], [], 0
    for tr, te in tscv.split(X):
        model = _make_regressor(kind)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        m, _ = _fold_metrics(y[te], pred)
        rmse.append(m["RMSE"]); dacc.append(m["DirAcc"]); wins += int(m["beats_base"])
    return rmse, dacc, wins


def walk_forward_deep(data, build_fn, n_splits, backcandles=30):
    X, y, _ = utils.windowed_return_dataset(data, backcandles)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmse, dacc, wins = [], [], 0
    for tr, te in tscv.split(X):
        # Fit feature + target scalers on this fold's train only.
        nf = X.shape[2]
        xs = StandardScaler().fit(X[tr].reshape(-1, nf))
        Xtr = xs.transform(X[tr].reshape(-1, nf)).reshape(X[tr].shape).astype("float32")
        Xte = xs.transform(X[te].reshape(-1, nf)).reshape(X[te].shape).astype("float32")
        ys = StandardScaler().fit(y[tr])
        ytr = ys.transform(y[tr]).astype("float32")

        model = build_fn(backcandles, nf)
        pred_s = utils.fit_predict(model, Xtr, ytr, Xte)
        pred = ys.inverse_transform(pred_s)
        m, _ = _fold_metrics(y[te], pred)
        rmse.append(m["RMSE"]); dacc.append(m["DirAcc"]); wins += int(m["beats_base"])
    return rmse, dacc, wins


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(stock="AAPL", start="2018-01-01", end="2024-06-01", n_splits=5, deep=False):
    data = utils.download_prices(stock, start, end)

    specs = [
        ("XGBoost", lambda: walk_forward_tree(data, "xgboost", n_splits)),
        ("RandomForest", lambda: walk_forward_tree(data, "rf", n_splits)),
    ]
    if deep:
        from model_cnn import _build_cnn
        from model_transformer import _build_transformer
        from model_hybrid import _build_cnn_lstm
        specs += [
            ("1D-CNN", lambda: walk_forward_deep(data, _build_cnn, n_splits)),
            ("Transformer", lambda: walk_forward_deep(data, _build_transformer, n_splits)),
            ("CNN-LSTM hybrid", lambda: walk_forward_deep(data, _build_cnn_lstm, n_splits)),
        ]

    rows = []
    for name, fn in specs:
        rmse, dacc, wins = fn()
        rows.append({
            "model": name,
            "RMSE_mean": np.mean(rmse),
            "RMSE_std": np.std(rmse),
            "DirAcc_mean": np.mean(dacc),
            "DirAcc_std": np.std(dacc),
            f"folds_beating_base/{n_splits}": wins,
        })

    board = pd.DataFrame(rows).sort_values("RMSE_mean").reset_index(drop=True)
    pd.set_option("display.float_format", lambda v: f"{v:.5f}")
    print(f"\nWalk-forward ({n_splits} folds) on {stock} {start} -> {end}\n")
    print(board.to_string(index=False))
    print("\nA model is only interesting if it beats the baseline in MOST folds "
          "AND its DirAcc_mean is clearly above 0.50.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2018-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--deep", action="store_true", help="also run the (slow) deep models")
    a = p.parse_args()
    run(a.stock, a.start, a.end, a.splits, a.deep)
