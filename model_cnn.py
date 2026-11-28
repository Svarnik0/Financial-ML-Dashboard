"""
model_cnn.py — 1D convolutional network over the look-back window.

Why a CNN for price series
--------------------------
A 1D-CNN slides learnable filters across the time axis, so it picks up LOCAL
shapes — a breakout, a volatility spike, a crossover — regardless of where in the
window they occur (translation invariance). It trains much faster than an LSTM
and is a common, strong component in the hybrid CNN-LSTM architectures the review
papers highlight. Here it's a standalone baseline you can compare head-to-head.

Shared design with the other deep models
-----------------------------------------
* Same windowed input as the LSTM (backcandles x features) built from the shared
  indicator set, so the comparison is apples-to-apples.
* Predicts the next-day RETURN (standardised), then reconstructs a price path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import utils

BACKCANDLES = 30


def _make_windowed_return_data(data: pd.DataFrame):
    """Build (X seq, y next-return, close-at-prediction-time) arrays."""
    df = utils.add_indicators(data)
    df["target_ret"] = df["Close"].pct_change().shift(-1)
    df = df.dropna().reset_index(drop=True)

    feats = df[utils.FEATURE_COLUMNS].to_numpy(dtype="float32")
    target = df["target_ret"].to_numpy(dtype="float32").reshape(-1, 1)
    close = df["Close"].to_numpy(dtype="float32")

    split_row = int(len(feats) * 0.8)
    x_scaler = StandardScaler().fit(feats[:split_row])   # fit on train only
    feats_s = x_scaler.transform(feats).astype("float32")

    X, _ = utils.make_sequences(feats_s, BACKCANDLES)
    y = target[BACKCANDLES:]
    close_aligned = close[BACKCANDLES:]

    s = split_row - BACKCANDLES
    return (X[:s], X[s:], y[:s], y[s:], close_aligned[s:])


def _build_cnn(backcandles: int, n_features: int):
    from keras.models import Sequential
    from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input
    model = Sequential([
        Input(shape=(backcandles, n_features)),
        Conv1D(64, kernel_size=3, activation="relu", padding="causal"),
        Conv1D(64, kernel_size=3, activation="relu", padding="causal"),
        MaxPooling1D(2),
        Dropout(0.2),
        Flatten(),
        Dense(32, activation="relu"),
        Dense(1, activation="linear"),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def predict_cnn(stock: str, start, end) -> pd.DataFrame:
    utils.set_seed(10)
    data = utils.download_prices(stock, start, end)
    X_train, X_test, y_train, y_test, close_test = _make_windowed_return_data(data)

    model = _build_cnn(BACKCANDLES, n_features=len(utils.FEATURE_COLUMNS))
    y_pred = utils.fit_predict(model, X_train, y_train, X_test).flatten()

    true_price = close_test * (1.0 + y_test.flatten())
    pred_price = close_test * (1.0 + y_pred)
    out = pd.DataFrame({"Test": true_price, "Pred": pred_price})
    out.attrs["metrics"] = utils.regression_metrics(y_test, y_pred)
    return out
