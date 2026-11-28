"""
debug_forecast.py — find exactly where the CNN-LSTM forecast turns into NaN.

Why this exists
---------------
When the Predictions page shows "$nan", the dashboard is a slow, awkward place to
debug. This script runs the SAME pipeline model_hybrid uses, but stops at every
stage and reports whether the numbers are still finite — so you can see the first
place NaN/inf appears without launching Streamlit over and over.

Run it
------
    py -3.10 test/debug_forecast.py AAPL
    py -3.10 test/debug_forecast.py AAPL CAT            # compare a broken vs working name
    py -3.10 test/debug_forecast.py AAPL --start 2018-01-01 --end 2026-11-28 --steps 21

Read it
-------
Each stage prints OK (all finite) or a FAIL with the NaN/inf counts. The first
FAIL is the culprit. Stages:
    1 download        raw prices
    2 adjust          split/dividend adjustment
    3 indicators      the feature columns
    4 window+scale    the arrays actually fed to the model
    5 train           does training itself go NaN? (needs TensorFlow)
    6 forecast        the recursive loop, step by step
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse

import numpy as np
import pandas as pd

import utils
import model_hybrid as MH
from model_cnn import _make_windowed_return_data, BACKCANDLES


def _report(name, arr) -> bool:
    """Print a finite/NaN/inf summary for an array. Returns True if all finite."""
    a = np.asarray(arr, dtype="float64")
    n_nan = int(np.isnan(a).sum())
    n_inf = int(np.isinf(a).sum())
    ok = (n_nan == 0 and n_inf == 0)
    finite = a[np.isfinite(a)]
    rng = (f"min={finite.min():.4g} max={finite.max():.4g}"
           if finite.size else "no finite values")
    flag = "OK  " if ok else "FAIL"
    print(f"    [{flag}] {name:<22} nan={n_nan:<6} inf={n_inf:<6} {rng}")
    return ok


def diagnose(ticker: str, start: str, end: str, steps: int = 21):
    print("=" * 72)
    print(f"DIAGNOSING  {ticker}   {start} -> {end}   (steps={steps})")
    print("=" * 72)

    # ---- 1 download ------------------------------------------------------- #
    print("[1] download_prices")
    data = utils.download_prices(ticker, start, end)
    print(f"    rows={len(data)}  cols={list(data.columns)}")
    print(f"    date range: {data.index[0].date()} -> {data.index[-1].date()}")
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in data.columns:
            _report(col, data[col].to_numpy())
    raw_ret = data["Close"].pct_change()
    worst = raw_ret.min()
    worst_day = raw_ret.idxmin()
    print(f"    worst raw 1-day return: {worst:+.3f} on {worst_day.date()} "
          f"({'<-- looks like an unadjusted split!' if worst < -0.5 else 'normal'})")
    bad = data.index[data["Close"].isna()]
    if len(bad):
        print(f"    !! Close is NaN on {len(bad)} row(s): "
              f"{', '.join(str(d.date()) for d in bad[:5])}"
              f"{' …' if len(bad) > 5 else ''}  (poisons the forecast seed)")

    # ---- 2 adjust --------------------------------------------------------- #
    print("[2] _adjust_ohlc (split/dividend)")
    adj = MH._adjust_ohlc(data)
    factor = (data["Adj Close"] / data["Close"].replace(0, np.nan))
    print(f"    adj factor: min={factor.min():.4g} max={factor.max():.4g}")
    adj_ret = adj["Close"].pct_change()
    print(f"    worst adjusted 1-day return: {adj_ret.min():+.3f} "
          f"({'still extreme!' if adj_ret.min() < -0.5 else 'cleaned'})")
    _report("adjusted Close", adj["Close"].to_numpy())

    # ---- 3 indicators ----------------------------------------------------- #
    print("[3] add_indicators (per feature, after warmup dropna)")
    ind = utils.add_indicators(adj).dropna(subset=utils.FEATURE_COLUMNS)
    print(f"    usable rows after dropna: {len(ind)}")
    all_ok = True
    for col in utils.FEATURE_COLUMNS:
        all_ok &= _report(col, ind[col].to_numpy())
    print(f"    --> indicators {'all finite' if all_ok else 'HAVE NON-FINITE VALUES'}")

    # ---- 4 window + scale ------------------------------------------------- #
    print("[4] windowed + scaled arrays")
    X_tr, X_te, y_tr, y_te, close_te = _make_windowed_return_data(adj)
    _report("X_train (scaled)", X_tr)
    _report("X_test  (scaled)", X_te)
    _report("y_train (returns)", y_tr)
    _report("y_test  (returns)", y_te)
    # what sanitization would change:
    nan_inf_X = int(np.isnan(X_tr).sum() + np.isinf(X_tr).sum())
    extreme_X = int((np.abs(np.nan_to_num(X_tr)) > 8).sum())
    extreme_y = int((np.abs(np.nan_to_num(y_tr)) > 0.25).sum())
    print(f"    sanitization would fix: {nan_inf_X} nan/inf in X, "
          f"clip {extreme_X} |X|>8 and {extreme_y} |y|>0.25")

    # ---- 5 train ---------------------------------------------------------- #
    print("[5] train the CNN-LSTM (this is where NaN weights usually appear)")
    try:
        def _san(a, lo, hi):
            return np.clip(np.nan_to_num(a, nan=0.0, posinf=hi, neginf=lo), lo, hi)
        X_tr_s, y_tr_s = _san(X_tr, -8.0, 8.0), _san(y_tr, -0.25, 0.25)

        utils.set_seed(10)
        model = MH._build_cnn_lstm(BACKCANDLES, n_features=len(utils.FEATURE_COLUMNS))
        hist = model.fit(X_tr_s, y_tr_s, epochs=30, batch_size=15,
                         validation_split=0.1, shuffle=False, verbose=0)
        losses = hist.history.get("loss", [])
        nan_epoch = next((i for i, L in enumerate(losses)
                          if not np.isfinite(L)), None)
        if nan_epoch is not None:
            print(f"    FAIL training loss became NaN at epoch {nan_epoch}")
        else:
            print(f"    loss: start={losses[0]:.5f} end={losses[-1]:.5f} "
                  f"({len(losses)} epochs)")
        weights = model.get_weights()
        bad_w = any((np.isnan(w).any() or np.isinf(w).any()) for w in weights)
        print(f"    {'FAIL' if bad_w else 'OK  '} model weights "
              f"{'contain NaN/inf' if bad_w else 'are all finite'}")
        y_pred = model.predict(_san(X_te, -8.0, 8.0), verbose=0).ravel()
        _report("y_pred (test)", y_pred)
        trained = model
    except ImportError as exc:
        print(f"    SKIPPED — TensorFlow/Keras not available here ({exc}).")
        trained = None
    except Exception as exc:  # noqa: BLE001
        print(f"    ERROR during training: {type(exc).__name__}: {exc}")
        trained = None

    # ---- 6 forecast loop -------------------------------------------------- #
    print("[6] recursive forecast loop (first finite / first NaN step)")
    if trained is None:
        print("    skipped (no trained model).")
    else:
        forecast, recent, method = MH._forecast_forward(
            adj, trained, steps, calendar_days=ticker.upper().endswith("-USD"))
        print(f"    method returned: {method}")
        _report("forecast values", forecast.to_numpy())
        if method == "drift":
            print("    --> model path produced NaN/empty; drift fallback was used.")
        else:
            print(f"    first forecast: {forecast.iloc[0]:.2f} on {forecast.index[0].date()}")
            print(f"    last  forecast: {forecast.iloc[-1]:.2f} on {forecast.index[-1].date()}")
    print()


def main():
    p = argparse.ArgumentParser(description="Debug the CNN-LSTM forecast pipeline.")
    p.add_argument("tickers", nargs="+", help="one or more tickers, e.g. AAPL CAT")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default=str(pd.Timestamp.today().date()))
    p.add_argument("--steps", type=int, default=21)
    a = p.parse_args()
    for t in a.tickers:
        try:
            diagnose(t, a.start, a.end, a.steps)
        except Exception as exc:  # noqa: BLE001
            print(f"\n!!! {t}: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
