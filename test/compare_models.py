"""Compare every model family on one ticker and print a leaderboard.

Run:  python compare_models.py            (needs network for real data)
This file is also the smoke test — if __SYNTHETIC__ is set it fakes the data.
"""

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, numpy as np, pandas as pd
import utils

def _fake(stock, start, end):
    n = 700
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 150 + np.cumsum(rng.normal(0, 1.2, n))
    return pd.DataFrame({
        "Open": close+rng.normal(0,.5,n), "High": close+np.abs(rng.normal(0,1,n)),
        "Low": close-np.abs(rng.normal(0,1,n)), "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6,5e6,n).astype(float),
    }, index=idx)

if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake

import model_trees, model_cnn, model_transformer, model_hybrid

def run(stock="AAPL", start="2021-01-01", end="2024-06-01"):
    rows = []
    # Deep + tree models return a price Test/Pred frame; metrics are in .attrs
    specs = [
        ("XGBoost (returns)", lambda: model_trees.predict_tree(stock,start,end,"xgboost")),
        ("RandomForest",      lambda: model_trees.predict_tree(stock,start,end,"rf")),
        ("1D-CNN",            lambda: model_cnn.predict_cnn(stock,start,end)),
        ("Transformer",       lambda: model_transformer.predict_transformer(stock,start,end)),
        ("CNN-LSTM hybrid",   lambda: model_hybrid.predict_cnn_lstm(stock,start,end)),
    ]
    for name, fn in specs:
        out = fn()
        m = out.attrs.get("metrics", {})
        rows.append((name, m.get("RMSE"), m.get("DirAcc"), m.get("R2")))

    # Persistence baseline (predict next return = 0). Every model must beat this.
    data = utils.download_prices(stock, start, end)
    _, _, close = utils.make_tabular(data)
    split = int(len(close) * 0.8)
    yt, yp = utils.persistence_baseline(close, slice(split, None))
    bm = utils.regression_metrics(yt, yp)
    rows.append(("Baseline (no-change)", bm["RMSE"], bm["DirAcc"], bm["R2"]))

    lb = pd.DataFrame(rows, columns=["model","RMSE(return)","DirAcc","R2(return)"])
    lb = lb.sort_values("RMSE(return)").reset_index(drop=True)
    print(lb.to_string(index=False))
    # importances from the tree model
    imp = model_trees.predict_tree(stock,start,end,"xgboost").attrs.get("importances",{})
    top = list(imp.items())[:5]
    print("\nTop features (XGBoost):", ", ".join(f"{k}={v:.3f}" for k,v in top))
    return lb

if __name__ == "__main__":
    run()
