"""
model_trees.py — gradient-boosted trees and random forest.

Why trees, and why this is a good complement to the LSTM
--------------------------------------------------------
Tree-based ensembles (XGBoost / random forest) are repeatedly reported in the
survey literature as strong, low-variance baselines for stock prediction — often
competitive with or better than deep nets on tabular technical-indicator inputs,
while training in seconds and giving you FEATURE IMPORTANCES for free. That last
point is the real value here: they tell you which indicators carry signal, which
feeds back into feature selection for every other model.

Design choices
--------------
* Predicts the NEXT-DAY RETURN (via utils.make_tabular), not the price level.
* Chronological train/test split — never shuffle time series.
* Reports return-space metrics AND reconstructs a predicted price path so the
  dashboard can still draw an actual-vs-predicted chart in the same format as
  the LSTM models.
* XGBoost if installed; falls back to sklearn's HistGradientBoosting / RF.
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import utils


def _make_regressor(kind: str):
    if kind == "xgboost":
        try:
            from xgboost import XGBRegressor
            return XGBRegressor(
                n_estimators=400, max_depth=4, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, random_state=10,
                n_jobs=-1, objective="reg:squarederror",
            )
        except Exception:
            kind = "gbr"  # fall through
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(
            n_estimators=400, max_depth=6, random_state=10, n_jobs=-1
        )
    # default / fallback
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        max_iter=400, max_depth=4, learning_rate=0.03, random_state=10
    )


def predict_tree(stock: str, start, end, kind: str = "xgboost") -> pd.DataFrame:
    """kind: 'xgboost' | 'rf' | 'gbr'. Returns a Test/Pred price frame."""
    utils.set_seed(10)
    data = utils.download_prices(stock, start, end)

    X, y_ret, close = utils.make_tabular(data, horizon=1)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y_ret[:split], y_ret[split:]

    model = _make_regressor(kind)
    model.fit(X_train, y_train)
    y_pred_ret = model.predict(X_test)

    # Reconstruct predicted next-day PRICE from today's close * (1 + pred return),
    # purely so the chart is in dollars and comparable to the LSTM output.
    close_test = close[split:]
    pred_price = close_test * (1.0 + y_pred_ret)
    true_price = close_test * (1.0 + y_test)

    out = pd.DataFrame({"Test": true_price, "Pred": pred_price})

    # Attach metrics + importances as frame attributes (handy, non-breaking).
    out.attrs["metrics"] = utils.regression_metrics(y_test, y_pred_ret)
    out.attrs["importances"] = _importances(model)
    return out


def _importances(model) -> dict:
    """Return {feature: importance} if the model exposes them."""
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return {}
    return dict(sorted(
        zip(utils.FEATURE_COLUMNS, (float(v) for v in imp)),
        key=lambda kv: kv[1], reverse=True,
    ))
