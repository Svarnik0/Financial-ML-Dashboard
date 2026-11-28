"""
three_class.py — up / down / STABLE classification.

Instead of forcing an up/down call on every day, add a third class: "stable"
(the move was small). A forward move is labelled using a VOLATILITY-SCALED band:

    up     if  fwd >  k * horizon_vol
    down   if  fwd < -k * horizon_vol
    stable otherwise

This separates two very different questions (as in the limit-order-book
literature):
  * VOLATILITY accuracy — can we predict WHETHER a big move happens (stable vs
    diverge)? Volatility clusters, so this should be clearly > its base rate.
  * DIRECTIONAL accuracy — given a big move, can we predict WHICH WAY (up vs
    down, within diverge)? This should be near 50% — direction stays hard.

The point: the model knows "a move is coming" better than "which way" — which is
why volatility is the forecastable part, not direction.

Usage
-----
    python three_class.py --sp500 --start 2012-01-01 --end 2024-06-01 --horizon 5 --band 0.5
    __SYNTHETIC__=1 python three_class.py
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
import direction_backtest as D   # synthetic patch


def _make_classifier():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.8, random_state=10,
                             n_jobs=-1, objective="multi:softprob", num_class=3,
                             eval_metric="mlogloss")
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, max_depth=4,
                                              learning_rate=0.03, random_state=10)


def run(tickers, start, end, horizon=5, band=0.5, n_splits=5):
    panel = F.build_panel(tickers, start, end, horizon)
    panel = panel.dropna(subset=["fwd", "vol_21"])
    # Volatility-scaled band: horizon vol = daily vol * sqrt(horizon).
    hvol = panel["vol_21"] * np.sqrt(horizon)
    cls = np.ones(len(panel), dtype=int)                 # 1 = stable
    cls[panel["fwd"].to_numpy() > band * hvol.to_numpy()] = 2    # up
    cls[panel["fwd"].to_numpy() < -band * hvol.to_numpy()] = 0   # down
    panel = panel.assign(cls=cls)

    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    print(f"Panel: {len(panel):,} rows, horizon={horizon}d, band={band}x vol")
    dist = pd.Series(cls).value_counts(normalize=True).sort_index()
    print(f"class mix — down {dist.get(0,0):.1%} | stable {dist.get(1,0):.1%} | "
          f"up {dist.get(2,0):.1%}")

    YT, YP = [], []
    for k in range(1, n_splits + 1):
        cut = init * k
        tr = panel[panel.index.isin(set(dates[: max(0, cut - horizon)]))]
        te = panel[panel.index.isin(set(dates[cut: cut + init]))]
        if te.empty or tr["cls"].nunique() < 3:
            continue
        clf = _make_classifier()
        clf.fit(tr[F.ALL_FEATURES].to_numpy("float32"), tr["cls"].to_numpy())
        YP.append(clf.predict(te[F.ALL_FEATURES].to_numpy("float32")))
        YT.append(te["cls"].to_numpy())

    yt = np.concatenate(YT); yp = np.concatenate(YP)

    # Overall 3-class accuracy vs predicting the majority class.
    overall = np.mean(yt == yp)
    majority = pd.Series(yt).value_counts(normalize=True).max()

    # Volatility accuracy: stable (1) vs diverge (not 1).
    div_t, div_p = (yt != 1), (yp != 1)
    vol_acc = np.mean(div_t == div_p)
    vol_base = max(div_t.mean(), 1 - div_t.mean())

    # Directional accuracy: within rows where BOTH true and pred are a big move.
    mask = div_t & div_p
    dir_acc = np.mean(yp[mask] == yt[mask]) if mask.sum() else float("nan")

    print("\n=== Three-class (up/down/stable) results, out-of-sample ===")
    print(f"overall 3-class accuracy : {overall*100:.2f}%   (majority-class {majority*100:.2f}%)")
    print(f"VOLATILITY accuracy      : {vol_acc*100:.2f}%   (base {vol_base*100:.2f}%)   "
          "<- is a big move coming?")
    print(f"DIRECTIONAL accuracy     : {dir_acc*100:.2f}%   (coin flip 50%)   "
          f"<- within a big move, which way?   [n={int(mask.sum()):,}]")

    # --- full look at DIRECTION in the 3-class setting --------------------- #
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    names = ["down", "stable", "up"]
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    print("\nConfusion matrix (rows = actual, % of each actual row):")
    print(f"  {'actual v pred':>13} {'down':>8} {'stable':>8} {'up':>8}")
    for i, nm in enumerate(names):
        print(f"  {nm:>12} {cmn[i,0]*100:7.1f}% {cmn[i,1]*100:7.1f}% {cmn[i,2]*100:7.1f}%")

    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=[0, 1, 2], zero_division=0)
    print("\nPer-class quality:")
    print(f"  {'class':>8} {'precision':>10} {'recall':>8} {'support':>9}")
    for i, nm in enumerate(names):
        print(f"  {nm:>8} {prec[i]*100:9.1f}% {rec[i]*100:7.1f}% {int(sup[i]):9,}")

    # The tradeable directional read: when the model SAYS up (or down), what
    # actually happens? If 'said up' is more often up than down, there's a real
    # directional edge beyond just calling a move.
    print("\nDirectional edge (what actually happens when the model commits):")
    for pc, nm in [(2, "UP"), (0, "DOWN")]:
        m = yp == pc
        if m.sum():
            a_down, a_stab, a_up = (np.mean(yt[m] == 0), np.mean(yt[m] == 1),
                                    np.mean(yt[m] == 2))
            edge = (a_up - a_down) if pc == 2 else (a_down - a_up)
            print(f"  predicted {nm:>4}: actual down {a_down*100:4.1f}% | "
                  f"stable {a_stab*100:4.1f}% | up {a_up*100:4.1f}%  "
                  f"-> right-way minus wrong-way = {edge*100:+.1f} pts")
    print("\nRead: the up/down ROWS of the confusion matrix and the 'directional "
          "edge' lines show whether direction itself is being predicted. A positive "
          "right-minus-wrong edge = genuine directional signal; near 0 = the model "
          "really only knows a move is coming, not its sign.")
    return overall


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2012-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--band", type=float, default=0.5, help="stable band width in units of vol")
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
    run(tickers, start, end, a.horizon, a.band, a.splits)
