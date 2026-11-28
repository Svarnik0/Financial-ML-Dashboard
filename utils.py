"""
utils.py — shared data + modelling helpers for the LSTM stock project.

Why this file exists
--------------------
The original project repeated the same download / indicator / windowing logic
in every LSTM_*.py file, and each copy drifted slightly. Centralising it here
means there is ONE place that has to understand the quirks of the current
yfinance / pandas / numpy versions, and every model benefits from the same
fixes (no data leakage, prices returned in real units, etc.).

Key compatibility problems this module solves
----------------------------------------------
1. yfinance (>= 0.2 / 1.x) returns a **MultiIndex** column frame, e.g.
   ('Close', 'AAPL'). The old code did `data.Close` / `data['Adj Close']`,
   which either returns a DataFrame instead of a Series or raises KeyError.
   `download_prices()` flattens that to plain single-level OHLCV columns.
2. yfinance now defaults to `auto_adjust=True`, which DROPS the 'Adj Close'
   column. We request `auto_adjust=False` and fall back to 'Close' if the
   broker/version still omits it, so downstream code can rely on 'Adj Close'.
3. pandas_ta imports `from numpy import NaN`, which was removed in numpy 2.0.
   Rather than depend on it, RSI/EMA/MACD are computed here with plain pandas.
"""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import pandas as pd

# yfinance emits pandas FutureWarnings from its own internals (empty Series
# dtype, etc.) that we can't fix and that clutter every run. Silence just those.
warnings.filterwarnings("ignore", category=FutureWarning, module=r"yfinance.*")
warnings.filterwarnings("ignore", message=".*empty Series.*")

import yfinance as yf


def set_seed(seed: int = 10) -> None:
    """Make a run reproducible across python / numpy / tensorflow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Data download  (cached + retrying)
# --------------------------------------------------------------------------- #
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".price_cache")


def _cache_path(stock, start, end):
    safe = f"{stock}_{start}_{end}".replace(os.sep, "_").replace(":", "-").replace(" ", "")
    return os.path.join(_CACHE_DIR, safe + ".pkl")


def download_prices(stock: str, start, end, use_cache: bool = True,
                    retries: int = 3) -> pd.DataFrame:
    """Download OHLCV and return a clean, single-level-column DataFrame.

    Guarantees columns Open, High, Low, Close, Adj Close, Volume. Caches each
    result to .price_cache/ so reruns are instant, and RETRIES with backoff on
    transient failures. The latter matters a lot for big universes: hammering
    Yahoo with hundreds of rapid requests gets you throttled, and yfinance
    reports a throttled/empty response as "possibly delisted" even for obviously
    live tickers (CAT, etc.). Retry + cache make that go away.
    """
    import time

    path = _cache_path(stock, start, end)
    if use_cache and os.path.exists(path):
        try:
            return pd.read_pickle(path)
        except Exception:
            pass  # corrupt cache -> re-download

    last_err = None
    for attempt in range(retries):
        try:
            data = yf.download(tickers=stock, start=start, end=end,
                               auto_adjust=False, progress=False)
            if data is not None and not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                if "Adj Close" not in data.columns and "Close" in data.columns:
                    data["Adj Close"] = data["Close"]
                if use_cache:
                    os.makedirs(_CACHE_DIR, exist_ok=True)
                    try:
                        data.to_pickle(path)
                    except Exception:
                        pass
                return data
        except Exception as e:  # noqa: BLE001  (timeouts, throttling, etc.)
            last_err = e
        time.sleep(1.5 * (attempt + 1))   # 1.5s, 3s, 4.5s backoff

    raise ValueError(
        f"No data for {stock!r} between {start} and {end} after {retries} tries"
        + (f" (last error: {last_err})" if last_err else "")
        + ". If the ticker is clearly live, this is usually Yahoo rate-limiting; "
          "rerun to use the cache and fill gaps."
    )


# --------------------------------------------------------------------------- #
# Technical indicators (plain pandas — no pandas_ta dependency)
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, length: int = 15) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing (the standard RSI)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/length
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def ema(close: pd.Series, length: int) -> pd.Series:
    """Exponential moving average."""
    return close.ewm(span=length, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Return (macd_line, signal_line, histogram)."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# --------------------------------------------------------------------------- #
# Windowing + splitting (shared by every model)
# --------------------------------------------------------------------------- #
def make_sequences(matrix: np.ndarray, backcandles: int, target_col: int = -1):
    """Turn a 2-D (timesteps, features) array into LSTM-ready sequences.

    Returns
    -------
    X : (samples, backcandles, features)
    y : (samples, 1)  -- the target_col value at the step AFTER each window
    """
    X, y = [], []
    for i in range(backcandles, matrix.shape[0]):
        X.append(matrix[i - backcandles:i, :])
        y.append(matrix[i, target_col])
    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="float32").reshape(-1, 1)
    return X, y


def train_test_split_sequential(X: np.ndarray, y: np.ndarray, train_frac: float = 0.8):
    """Chronological split — NEVER shuffle time series before splitting."""
    split = int(len(X) * train_frac)
    return X[:split], X[split:], y[:split], y[split:]


# --------------------------------------------------------------------------- #
# Model building + training (shared)
# --------------------------------------------------------------------------- #
def build_lstm(backcandles: int, n_features: int, units: int = 64):
    """A small stacked-LSTM regressor, built the Keras 3 way.

    Keras 3 prefers an explicit Input layer over passing `input_shape=` to the
    first recurrent layer (which now raises a warning), so we start with Input.
    """
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout, Input

    model = Sequential([
        Input(shape=(backcandles, n_features)),
        LSTM(units, return_sequences=True),
        Dropout(0.2),
        LSTM(units),
        Dropout(0.2),
        Dense(1, activation="linear"),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def fit_predict(model, X_train, y_train, X_test, epochs: int = 30, batch_size: int = 15):
    """Train with early stopping and return raw predictions for X_test."""
    from keras.callbacks import EarlyStopping

    early = EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True, verbose=0
    )
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=False,          # keep temporal order inside the training set
        callbacks=[early],
        verbose=0,
    )
    return model.predict(X_test, verbose=0)


# --------------------------------------------------------------------------- #
# Feature engineering (shared by every model family)
# --------------------------------------------------------------------------- #
def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add a standard technical-indicator set to a clean OHLCV frame.

    The literature (e.g. the feature-selection reviews) repeatedly finds that a
    compact, well-chosen indicator set — momentum (RSI), trend (EMAs, MACD),
    volatility and volume — beats dumping raw prices into the model. These are
    the inputs the tree / CNN / transformer models below share.
    """
    out = data.copy()
    close = out["Close"]
    out["ret1"] = close.pct_change()                 # 1-day return
    out["ret5"] = close.pct_change(5)                # 1-week return
    out["rsi"] = rsi(close, 14)
    out["ema_ratio_f"] = close / ema(close, 20) - 1  # distance from fast EMA
    out["ema_ratio_s"] = close / ema(close, 50) - 1  # distance from slow EMA
    macd_line, signal_line, hist = macd(close)
    out["macd"] = macd_line
    out["macd_hist"] = hist
    out["volatility"] = out["ret1"].rolling(20).std()        # realised vol
    out["volume_z"] = (
        (out["Volume"] - out["Volume"].rolling(20).mean())
        / out["Volume"].rolling(20).std()
    )                                                        # volume surprise
    out["hl_range"] = (out["High"] - out["Low"]) / close     # intraday range
    return out


FEATURE_COLUMNS = [
    "ret1", "ret5", "rsi", "ema_ratio_f", "ema_ratio_s",
    "macd", "macd_hist", "volatility", "volume_z", "hl_range",
]


def make_tabular(data: pd.DataFrame, horizon: int = 1):
    """Build (features, next-day return, close prices) for tree-style models.

    Target is the FORWARD return, not the price level. Predicting returns is the
    single biggest modelling fix here: price levels are near-non-stationary, so a
    model can score a great-looking R² just by echoing today's price, while
    being useless. Returns force the model to predict the thing that's actually
    hard — and hard to fake.
    """
    df = add_indicators(data)
    df["target_ret"] = df["Close"].pct_change(horizon).shift(-horizon)
    df = df.dropna()
    X = df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    y = df["target_ret"].to_numpy(dtype="float32")
    close = df["Close"].to_numpy(dtype="float32")
    return X, y, close


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def directional_accuracy(y_true, y_pred) -> float:
    """Fraction of steps where the predicted direction matches reality.

    For trading this matters far more than RMSE: being 50.1% right on direction
    can be profitable, while a tiny RMSE on a model that always predicts
    'tomorrow == today' is worthless.
    """
    import numpy as np
    yt, yp = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    return float(np.mean(np.sign(yt) == np.sign(yp)))


def regression_metrics(y_true, y_pred) -> dict:
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    yt, yp = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        "DirAcc": directional_accuracy(yt, yp),
    }


def windowed_return_dataset(data: pd.DataFrame, backcandles: int = 30):
    """Full (unscaled, unsplit) windowed arrays for deep models.

    Returns X (samples, backcandles, features), y next-day return (samples,1),
    and close-at-prediction-time (samples,). Scaling + splitting are left to the
    caller so walk-forward folds can fit their scaler on each fold's train only.
    """
    df = add_indicators(data)
    df["target_ret"] = df["Close"].pct_change().shift(-1)
    df = df.dropna().reset_index(drop=True)
    feats = df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    target = df["target_ret"].to_numpy(dtype="float32").reshape(-1, 1)
    close = df["Close"].to_numpy(dtype="float32")
    X, _ = make_sequences(feats, backcandles)
    y = target[backcandles:]
    close_aligned = close[backcandles:]
    return X, y, close_aligned


def persistence_baseline(close: np.ndarray, test_slice: slice):
    """Naive baseline: predict next return = 0 (i.e. tomorrow == today).

    EVERY model must beat this to be worth anything. The first paper you sent
    never compared against it — and its negative R² suggests it would not have.
    Returns (y_true_returns, y_pred_returns) over the test slice.
    """
    ret = np.diff(close) / close[:-1]
    y_true = ret[test_slice]
    y_pred = np.zeros_like(y_true)   # "no change" forecast
    return y_true, y_pred
