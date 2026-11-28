"""
macro_features.py — add cross-asset / macro context (idea 3, the practical route).

The only way to beat an efficient price is information the price history doesn't
already contain. News sentiment is one source (and the free API only gave 12
months); cross-asset/macro data is another, and it's FREE and multi-year via
yfinance:

  ^VIX        implied volatility / fear gauge
  ^TNX, ^IRX  10-year and 13-week Treasury yields  -> level + term spread
  SPY         broad market                         -> momentum, trend
  CL=F        crude oil                             -> macro/inflation proxy
  DX-Y.NYB    US dollar index                       -> risk-on/off proxy

This module fetches those, builds features, and A/B-tests a pooled direction
model WITH vs WITHOUT them (same design as sentiment_backtest), so you see
whether they add signal rather than assuming it.

Usage
-----
    python macro_features.py --tickers AAPL,MSFT,GOOGL,AMZN,JPM --start 2015-01-01 --end 2024-06-01
    python macro_features.py AAPL 2015-01-01 2024-06-01 --horizon 5
    __SYNTHETIC__=1 python macro_features.py     # offline self-test (macro carries signal)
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

MACRO_FEATURES = ["vix", "vix_chg", "yield10", "term_spread",
                  "mkt_ret5", "oil_chg5", "usd_chg5"]


# --------------------------------------------------------------------------- #
# Offline self-test data (stocks + macro, with macro carrying real signal)
# --------------------------------------------------------------------------- #
_N = 1500
_IDX = pd.date_range("2015-01-01", periods=_N, freq="B")
_VIX = pd.Series(
    (18 + np.cumsum(np.random.default_rng(999).normal(0, 0.3, _N))).clip(9, 45),
    index=_IDX,
)
_MACRO_BASE = {"^VIX": None, "^TNX": 25, "^IRX": 15, "SPY": 300, "CL=F": 60, "DX-Y.NYB": 95}


def _fake(stock, start, end):
    rng = np.random.default_rng(abs(hash(stock)) % 2000)
    if stock in _MACRO_BASE:
        if stock == "^VIX":
            close = _VIX.to_numpy()
        else:
            b = _MACRO_BASE[stock]
            close = b + np.cumsum(rng.normal(0, b * 0.01, _N))
    else:
        # Tomorrow's return falls when VIX rises today -> today's vix_chg (a macro
        # FEATURE) genuinely predicts the next step, so macro should help.
        vix_chg = _VIX.pct_change().fillna(0).to_numpy()
        r = np.empty(_N); r[0] = 0.0
        for t in range(1, _N):
            r[t] = -0.8 * vix_chg[t - 1] + 0.01 * rng.normal()
        close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({
        "Open": close, "High": close * 1.001, "Low": close * 0.999, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, _N).astype(float),
    }, index=_IDX)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


# --------------------------------------------------------------------------- #
# Macro fetch + feature build
# --------------------------------------------------------------------------- #
def _close(sym, start, end):
    return utils.download_prices(sym, start, end)["Close"]


def fetch_macro(start, end) -> pd.DataFrame:
    """Date-indexed macro features. Any symbol that fails is simply skipped."""
    out = pd.DataFrame()
    try:
        vix = _close("^VIX", start, end)
        out["vix"] = vix
        out["vix_chg"] = vix.pct_change()
    except Exception as e:  # noqa: BLE001
        print(f"  VIX skipped: {e}")
    try:
        t10 = _close("^TNX", start, end) / 10.0
        out["yield10"] = t10
        try:
            t13 = _close("^IRX", start, end) / 10.0
            out["term_spread"] = (t10 - t13)
        except Exception:
            out["term_spread"] = t10.diff(21)
    except Exception as e:  # noqa: BLE001
        print(f"  yields skipped: {e}")
    try:
        spy = _close("SPY", start, end)
        out["mkt_ret5"] = spy.pct_change(5)
    except Exception as e:  # noqa: BLE001
        print(f"  SPY skipped: {e}")
    try:
        out["oil_chg5"] = _close("CL=F", start, end).pct_change(5)
    except Exception:
        pass
    try:
        out["usd_chg5"] = _close("DX-Y.NYB", start, end).pct_change(5)
    except Exception:
        pass
    return out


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


def _pooled(tickers, start, end, horizon, macro):
    frames = []
    macro_cols = [c for c in MACRO_FEATURES if c in macro.columns]
    for tk in tickers:
        try:
            df = utils.add_indicators(utils.download_prices(tk, start, end)).copy()
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})"); continue
        df["dir"] = (df["Close"].pct_change(horizon).shift(-horizon) > 0).astype("float")
        if macro_cols:
            m = macro.reindex(df.index).ffill()
            for c in macro_cols:
                df[c] = m[c].values
        frames.append(df)
    if not frames:
        return None, macro_cols
    pooled = pd.concat(frames).sort_index()
    return pooled, macro_cols


def _walk(pooled, feat_cols, horizon, n_splits):
    pooled = pooled.dropna(subset=feat_cols + ["dir"])
    dates = np.array(sorted(pooled.index.unique()))
    init = len(dates) // (n_splits + 1)
    edges = []
    for k in range(1, n_splits + 1):
        cut = init * k
        te = pooled[pooled.index.isin(set(dates[cut: cut + init]))]
        tr = pooled[pooled.index.isin(set(dates[: max(0, cut - horizon)]))]
        if te.empty or tr["dir"].nunique() < 2:
            continue
        clf = _make_classifier()
        clf.fit(tr[feat_cols].to_numpy("float32"), tr["dir"].astype(int).to_numpy())
        pred = clf.predict(te[feat_cols].to_numpy("float32"))
        yte = te["dir"].astype(int).to_numpy()
        base = max(np.mean(yte == 0), np.mean(yte == 1))
        edges.append(accuracy_score(yte, pred) - base)
    return np.mean(edges), np.std(edges)


def run(tickers, start, end, horizon=5, n_splits=5):
    if os.environ.get("__SYNTHETIC__"):
        print("[offline self-test: stock direction partly driven by VIX]")
    macro = fetch_macro(start, end)
    print(f"Macro features available: {[c for c in MACRO_FEATURES if c in macro.columns]}")

    pooled, macro_cols = _pooled(tickers, start, end, horizon, macro)
    if pooled is None:
        raise SystemExit("No tickers downloaded.")

    base_edge, base_std = _walk(pooled, list(utils.FEATURE_COLUMNS), horizon, n_splits)
    macro_edge, macro_std = _walk(pooled, list(utils.FEATURE_COLUMNS) + macro_cols,
                                  horizon, n_splits)

    board = pd.DataFrame([
        {"features": "technical only", "mean_edge": base_edge, "std_edge": base_std},
        {"features": "technical + macro", "mean_edge": macro_edge, "std_edge": macro_std},
    ])
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nMacro A/B (horizon={horizon}d, {len(tickers)} tickers, {n_splits} folds)\n")
    print(board.to_string(index=False))
    print(f"\nEdge change from adding macro: {macro_edge - base_edge:+.4f}")
    print("Positive => cross-asset context adds signal the price history lacked.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2015-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--splits", type=int, default=5)
    a = p.parse_args()
    start = a.start_flag or a.start
    end = a.end_flag or a.end
    tickers = ([t.strip().upper() for t in a.tickers.split(",")] if a.tickers
               else [a.stock])
    run(tickers, start, end, a.horizon, a.splits)
