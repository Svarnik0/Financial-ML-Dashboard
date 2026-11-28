"""
tb_backtest.py — does triple-barrier labeling beat the naive fixed-horizon label?

Runs a purged walk-forward classification comparison:
  A) target = sign of the NEXT-DAY return      (the naive fixed-horizon label)
  B) target = triple-barrier binary up/down     (vol-scaled, path-aware)

For each, an XGBoost classifier is trained per fold and scored on accuracy and
EDGE OVER BASE RATE (accuracy minus the majority-class share — the bar a
classifier must clear to be worth anything). We also report precision on the
"up" class, which is what a long-only trader actually cares about.

Purging
-------
Triple-barrier labels look up to `max_h` days into the future, so the last
`max_h` training rows overlap the test fold and would leak. We PURGE them from
each training fold (a simple embargo), as the financial-ML literature prescribes.

Usage
-----
    python tb_backtest.py AAPL 2015-01-01 2024-06-01
    python tb_backtest.py AAPL 2015-01-01 2024-06-01 --pt 2 --sl 1 --horizon 10
    __SYNTHETIC__=1 python tb_backtest.py        # offline self-test
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import utils
import labeling as L


def _fake(stock, start, end):
    n = 1200
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    # Mild momentum so there IS something learnable (unlike a pure random walk).
    steps = np.zeros(n)
    for t in range(1, n):
        steps[t] = 0.15 * steps[t - 1] + rng.normal(0, 1.0)
    close = 150 + np.cumsum(steps)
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


def _purged_walk_forward(X, y, n_splits, purge):
    from sklearn.metrics import accuracy_score, precision_score
    tscv = TimeSeriesSplit(n_splits=n_splits)
    accs, edges, precs = [], [], []
    for tr, te in tscv.split(X):
        tr = tr[:-purge] if purge and len(tr) > purge else tr   # PURGE overlap
        if len(np.unique(y[tr])) < 2:
            continue
        clf = _make_classifier()
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        acc = accuracy_score(y[te], pred)
        base = max(np.mean(y[te] == 0), np.mean(y[te] == 1))  # majority-class share
        accs.append(acc)
        edges.append(acc - base)
        precs.append(precision_score(y[te], pred, pos_label=1, zero_division=0))
    return np.mean(accs), np.mean(edges), np.mean(precs)


def _pooled_frame(tickers, start, end, pt, sl, horizon):
    """Download several tickers, triple-barrier-label each, pool into one
    date-indexed frame with a 'ticker' column."""
    frames = []
    for tk in tickers:
        try:
            data = utils.download_prices(tk, start, end)
            f = L.make_tb_frame(data, pt, sl, horizon).copy()
            f["ticker"] = tk
            frames.append(f)
            print(f"  {tk}: {len(f)} labeled rows")
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})")
    if not frames:
        raise SystemExit("No tickers downloaded.")
    pooled = pd.concat(frames).sort_index()  # sort by DATE across all tickers
    return pooled


def run_pooled(tickers, start, end, pt=1.5, sl=1.5, horizon=10, n_splits=5):
    print(f"\nPooling {len(tickers)} tickers…")
    pooled = _pooled_frame(tickers, start, end, pt, sl, horizon)
    dates = np.array(sorted(pooled.index.unique()))
    print(f"\nPooled dataset: {len(pooled):,} samples across {len(tickers)} tickers, "
          f"{len(dates)} trading days")

    from sklearn.metrics import accuracy_score, precision_score
    feat = utils.FEATURE_COLUMNS
    # Expanding-window folds over the DATE axis (not rows), with an embargo so
    # forward-looking labels near the boundary can't leak across tickers.
    init = len(dates) // (n_splits + 1)
    accs, edges, precs, sizes = [], [], [], []
    for k in range(1, n_splits + 1):
        cut = init * k
        test_dates = set(dates[cut: cut + init])
        train_dates = set(dates[: max(0, cut - horizon)])   # embargo = horizon days
        tr = pooled[pooled.index.isin(train_dates)]
        te = pooled[pooled.index.isin(test_dates)]
        if te.empty or tr["bin"].nunique() < 2:
            continue
        clf = _make_classifier()
        clf.fit(tr[feat].to_numpy("float32"), tr["bin"].astype(int).to_numpy())
        pred = clf.predict(te[feat].to_numpy("float32"))
        yte = te["bin"].astype(int).to_numpy()
        base = max(np.mean(yte == 0), np.mean(yte == 1))
        accs.append(accuracy_score(yte, pred))
        edges.append(accuracy_score(yte, pred) - base)
        precs.append(precision_score(yte, pred, pos_label=1, zero_division=0))
        sizes.append(len(te))

    board = pd.DataFrame({
        "fold": range(1, len(accs) + 1), "test_samples": sizes,
        "Acc": accs, "Edge_vs_base": edges, "Up_precision": precs,
    })
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nPooled triple-barrier walk-forward "
          f"(pt={pt}, sl={sl}, horizon={horizon})\n")
    print(board.to_string(index=False))
    print(f"\nMean Edge_vs_base: {np.mean(edges):+.4f}  "
          f"(std {np.std(edges):.4f}) over {len(accs)} folds")
    print("Pooling many tickers is a far bigger, harder test than one stock — "
          "a positive mean edge here would actually mean something.")
    return board


def run(stock, start, end, pt=1.5, sl=1.5, horizon=10, n_splits=5):
    data = utils.download_prices(stock, start, end)

    # A) naive next-day sign label on the same features
    Xa, ya_ret, _ = utils.make_tabular(data)
    ya = (ya_ret > 0).astype("int32")

    # B) triple-barrier label
    Xb, yb, _, _, meta = L.make_tb_dataset(data, pt, sl, horizon)

    acc_a, edge_a, prec_a = _purged_walk_forward(Xa, ya, n_splits, purge=1)
    acc_b, edge_b, prec_b = _purged_walk_forward(Xb, yb, n_splits, purge=horizon)

    board = pd.DataFrame([
        {"label": "next-day sign", "Acc": acc_a, "Edge_vs_base": edge_a, "Up_precision": prec_a},
        {"label": "triple-barrier", "Acc": acc_b, "Edge_vs_base": edge_b, "Up_precision": prec_b},
    ])
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nTriple-barrier backtest on {stock} {start}->{end} "
          f"(pt={pt}, sl={sl}, horizon={horizon}, {n_splits} folds, purged)\n")
    print(board.to_string(index=False))

    dist = meta["touched"].value_counts(normalize=True)
    print("\nBarrier hit distribution:",
          ", ".join(f"{k}={v:.0%}" for k, v in dist.items()))
    print("Edge_vs_base > 0 means the model beats guessing the majority class. "
          "That is the number to watch.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2015-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--pt", type=float, default=1.5, help="profit barrier (x volatility)")
    p.add_argument("--sl", type=float, default=1.5, help="stop barrier (x volatility)")
    p.add_argument("--horizon", type=int, default=10, help="time barrier (days)")
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--tickers", default=None,
                   help="comma-separated universe to POOL, e.g. AAPL,MSFT,GOOGL,AMZN,"
                        "JPM,XOM,JNJ,PG,KO,WMT. Overrides the single-ticker run.")
    # Date FLAGS that take precedence over the positionals. Use these with
    # --tickers so the dates can't accidentally land in the stock/start slots:
    #   tb_backtest.py --tickers AAPL,MSFT --start 2015-01-01 --end 2024-06-01
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    a = p.parse_args()

    start = a.start_flag or a.start
    end = a.end_flag or a.end
    if start == end:
        raise SystemExit(f"start and end are both {start}. If you put --tickers "
                         "before the dates, use --start/--end flags instead.")

    if a.tickers:
        tks = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
        run_pooled(tks, start, end, a.pt, a.sl, a.horizon, a.splits)
    else:
        run(a.stock, start, end, a.pt, a.sl, a.horizon, a.splits)
