"""
direction_proba.py — predict the PROBABILITY of absolute up/down, and measure how
honest those probabilities are.

The idea you asked about: instead of a hard "it goes down", output "60% down /
40% up". A classifier does this natively (predict_proba). The hard question is
not whether you can print a probability — it's:

  * CALIBRATION: when the model says 60%, does it happen ~60% of the time?
  * SHARPNESS:  how far from the base rate do the probabilities actually spread?

For an efficient market, a well-built model will be CALIBRATED but not SHARP: its
probabilities cluster near the base rate (~the unconditional up-rate), and it
rarely says a confident 60/40. If it routinely did, that would be a huge
exploitable edge — which doesn't exist for daily direction. This script shows
exactly how narrow the spread is, out-of-sample.

Metrics
-------
  base_rate          unconditional % up in the test data
  Brier / Brier_base model's Brier score vs always-predicting the base rate
  BSS                Brier Skill Score = 1 - Brier/Brier_base (>0 beats base rate)
  prob spread        min / mean / max / std of predicted P(up)
  calibration table  predicted-probability bins vs actual up-frequency
  confident calls    how often |P-0.5| > 0.10, and whether those are reliable

Usage
-----
    python direction_proba.py --sp500 --start 2012-01-01 --end 2024-06-01 --horizon 5
    python direction_proba.py --tickers AAPL,MSFT,... --horizon 1
    __SYNTHETIC__=1 python direction_proba.py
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
import direction_backtest as D   # synthetic patch + helpers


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


def _report(name, P, Y, base):
    brier = np.mean((P - Y) ** 2)
    brier_base = np.mean((base - Y) ** 2)
    bss = 1 - brier / brier_base
    print(f"\n--- {name} ---")
    print(f"Brier {brier:.4f} | Brier(base) {brier_base:.4f} | "
          f"BSS {bss:+.4f} (>0 beats base rate)")
    print(f"predicted P(up): min {P.min():.3f} | mean {P.mean():.3f} | "
          f"max {P.max():.3f} | std {P.std():.3f}")
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(P, bins) - 1, 0, 9)
    print(f"  {'pred bin':>10} {'avg pred':>9} {'actual up':>10} {'n':>9}")
    for b in range(10):
        m = idx == b
        if m.sum():
            print(f"  {bins[b]:.1f}-{bins[b+1]:.1f}{'':>2} {P[m].mean():9.3f} "
                  f"{Y[m].mean():10.3f} {m.sum():9d}")
    conf = np.abs(P - 0.5) > 0.10
    print(f"confident calls (P>0.60 or P<0.40): {conf.mean()*100:.1f}%", end="")
    if conf.sum():
        hit = np.mean((P[conf] > 0.5) == (Y[conf] == 1))
        print(f" | their hit rate {hit*100:.1f}% (base {max(base,1-base)*100:.1f}%)")
    else:
        print()
    return bss


def run(tickers, start, end, horizon=5, n_splits=5):
    from sklearn.isotonic import IsotonicRegression
    panel = F.build_panel(tickers, start, end, horizon)
    panel = panel.dropna(subset=["fwd"])
    panel["up"] = (panel["fwd"] > 0).astype(int)      # ABSOLUTE direction target
    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    print(f"Panel: {len(panel):,} rows, {len(dates)} days, horizon={horizon}d")

    P_raw, P_cal, Y = [], [], []
    for k in range(1, n_splits + 1):
        cut = init * k
        tr = panel[panel.index.isin(set(dates[: max(0, cut - horizon)]))].sort_index()
        te = panel[panel.index.isin(set(dates[cut: cut + init]))]
        if te.empty or tr["up"].nunique() < 2:
            continue
        # Fit on the first 80% of train; hold out the last 20% to LEARN the
        # calibration map (isotonic) — no test leakage.
        c80 = int(len(tr) * 0.8)
        fit_part, cal_part = tr.iloc[:c80], tr.iloc[c80:]
        clf = _make_classifier()
        clf.fit(fit_part[F.ALL_FEATURES].to_numpy("float32"), fit_part["up"].to_numpy())

        p_raw = clf.predict_proba(te[F.ALL_FEATURES].to_numpy("float32"))[:, 1]
        src = clf.predict_proba(cal_part[F.ALL_FEATURES].to_numpy("float32"))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(src, cal_part["up"].to_numpy())
        p_cal = iso.predict(p_raw)

        P_raw.append(p_raw); P_cal.append(p_cal); Y.append(te["up"].to_numpy())

    P_raw = np.concatenate(P_raw); P_cal = np.concatenate(P_cal); Y = np.concatenate(Y)
    base = Y.mean()
    print(f"\n=== Probabilistic absolute direction (out-of-sample) ===")
    print(f"base rate (actual % up): {base*100:.2f}%")
    _report("RAW probabilities", P_raw, Y, base)
    _report("CALIBRATED (isotonic)", P_cal, Y, base)
    print("\nAfter calibration, 'avg pred' should ~match 'actual up' in every bin "
          "(honest probabilities). Watch the spread COLLAPSE toward the base rate — "
          "that compression IS the answer: the market rarely supports a real 60/40 "
          "on absolute direction.")
    return base


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2012-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=5)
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
    run(tickers, start, end, a.horizon, a.splits)
