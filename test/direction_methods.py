"""
direction_methods.py — three literature-backed ideas for sharpening direction:

  (2) NONLINEAR vs LINEAR  — logistic regression vs XGBoost. Gu-Kelly-Xiu trace
      ML's gains to nonlinear feature INTERACTIONS; this shows the gap.
  (1) ENSEMBLE / AGREEMENT — average logistic + random forest + XGBoost. Studies
      find accuracy rises when models agree.
  (3) CONFIDENCE THRESHOLDING — only act on high-conviction predictions. The
      coverage/accuracy curve shows accuracy climbing as you trade less often.

Binary up/down target, pooled cross-section, walk-forward, out-of-sample.

(Idea 4, up/down/stable, is in three_class.py. Idea 5, alternative data, is the
news work on the roadmap — it needs historical news, so it lives there.)

Usage
-----
    python direction_methods.py --sp500 --start 2012-01-01 --end 2024-06-01 --horizon 5
    __SYNTHETIC__=1 python direction_methods.py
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


def _models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    out = {"logistic (linear)": LogisticRegression(max_iter=200, C=1.0),
           "random forest": RandomForestClassifier(n_estimators=120, max_depth=8,
                                                    random_state=10, n_jobs=-1)}
    try:
        from xgboost import XGBClassifier
        out["xgboost (nonlinear)"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, random_state=10, n_jobs=-1, eval_metric="logloss")
    except Exception:
        pass
    return out


def run(tickers, start, end, horizon=5, n_splits=5):
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, accuracy_score

    panel = F.build_panel(tickers, start, end, horizon)
    panel = panel.dropna(subset=["fwd"])
    panel["up"] = (panel["fwd"] > 0).astype(int)
    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    feats = F.ALL_FEATURES
    print(f"Panel: {len(panel):,} rows, horizon={horizon}d")

    # Collect out-of-sample probabilities per model, plus the ensemble.
    preds = {name: [] for name in _models()}
    ens, Y = [], []
    for k in range(1, n_splits + 1):
        cut = init * k
        tr = panel[panel.index.isin(set(dates[: max(0, cut - horizon)]))]
        te = panel[panel.index.isin(set(dates[cut: cut + init]))]
        if te.empty or tr["up"].nunique() < 2:
            continue
        sc = StandardScaler().fit(tr[feats].to_numpy("float32"))
        Xtr = sc.transform(tr[feats].to_numpy("float32"))
        Xte = sc.transform(te[feats].to_numpy("float32"))
        ytr = tr["up"].to_numpy()
        fold_probs = []
        for name, m in _models().items():
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            preds[name].append(p); fold_probs.append(p)
        ens.append(np.mean(fold_probs, axis=0))
        Y.append(te["up"].to_numpy())

    Y = np.concatenate(Y)
    base = max(Y.mean(), 1 - Y.mean())
    rows = []
    allp = {name: np.concatenate(ps) for name, ps in preds.items()}
    allp["ENSEMBLE (avg)"] = np.concatenate(ens)
    for name, p in allp.items():
        acc = accuracy_score(Y, (p > 0.5).astype(int))
        auc = roc_auc_score(Y, p)
        rows.append({"model": name, "accuracy_%": acc*100, "AUC": auc})
    board = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\n(1)+(2) Models  [base rate {base*100:.2f}%, AUC 0.5 = no skill]\n")
    print(board.to_string(index=False))

    # (3) Confidence thresholding on the ensemble.
    p = allp["ENSEMBLE (avg)"]
    print("\n(3) Confidence thresholding (ensemble): trade only |P-0.5| > t\n")
    print(f"  {'threshold':>10} {'coverage':>9} {'accuracy':>9}")
    for t in (0.0, 0.02, 0.05, 0.10, 0.15):
        m = np.abs(p - 0.5) > t
        if m.sum() == 0:
            continue
        acc = np.mean((p[m] > 0.5) == (Y[m] == 1))
        print(f"  {t:10.2f} {m.mean()*100:8.1f}% {acc*100:8.2f}%")
    print(f"\n  (base rate to beat: {base*100:.2f}%)")
    print("\nReads: XGBoost/ensemble AUC above 0.5 and above logistic = nonlinear "
          "interactions help. Accuracy rising with the threshold = confidence "
          "thresholding works (trade less, hit more).")
    return board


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
