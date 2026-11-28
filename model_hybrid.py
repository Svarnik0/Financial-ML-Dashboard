"""
model_hybrid.py — CNN-LSTM hybrid.

This is the model the Shah, Vaidya & Shah (2022) review singles out: a CNN-LSTM
hybrid. The idea from that paper is that the two architectures are good at
different things — CNN captures rapid, local changes and trend; LSTM captures
longer sequence memory and is strongest on the price level — so stacking a Conv
front-end before an LSTM back-end tends to beat either one alone, especially on
higher-frequency data.

Architecture
------------
Conv1D (local feature extraction over the window)
  -> Conv1D
  -> MaxPooling1D
  -> LSTM (sequence modelling of the extracted features)
  -> Dense head

Same windowed, indicator-based input and next-day-return target as model_cnn /
model_transformer, so it drops straight into compare_models.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import utils
from model_cnn import _make_windowed_return_data, BACKCANDLES


def _build_cnn_lstm(backcandles: int, n_features: int):
    from keras.models import Sequential
    from keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Input
    from keras.optimizers import Adam
    model = Sequential([
        Input(shape=(backcandles, n_features)),
        # CNN front-end: extract local patterns (breakouts, spikes, crossovers).
        Conv1D(64, kernel_size=3, activation="relu", padding="causal"),
        Conv1D(64, kernel_size=3, activation="relu", padding="causal"),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        # LSTM back-end: model the sequence of those extracted features.
        LSTM(64),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="linear"),
    ])
    # clipnorm bounds the gradient step so a single outlier day (e.g. a split
    # gap, a bad tick) can't send the weights to NaN — the usual cause of an
    # all-NaN forecast. A Huber loss is also far less outlier-sensitive than MSE.
    model.compile(optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
                  loss="huber", metrics=["mae"])
    return model


def _adjust_ohlc(data: pd.DataFrame) -> pd.DataFrame:
    """Rescale OHLC into a split/dividend-adjusted, *continuous* series.

    Prices are downloaded with auto_adjust=False, so a corporate action (e.g.
    AAPL's 4-for-1 split on 2020-08-31) shows up as a huge overnight jump in the
    raw Close — a fake ~-75% one-day return. That single outlier destabilises the
    CNN-LSTM (exploding scaler / loss) and can drive its weights to NaN, which is
    why an unsplit name like CAT trains fine while AAPL returns NaN forecasts.

    Yahoo's 'Adj Close' already encodes the cumulative split+dividend factor, so
    multiplying OHLC by (Adj Close / Close) yields a smooth, jump-free series.
    Crypto has Adj Close == Close, so the factor is 1 and nothing changes.
    """
    out = data.copy()
    if "Adj Close" not in out.columns or "Close" not in out.columns:
        return out
    close = out["Close"].replace(0, np.nan)
    factor = (out["Adj Close"] / close).replace([np.inf, -np.inf], np.nan)
    factor = factor.ffill().bfill().fillna(1.0)
    for col in ["Open", "High", "Low", "Close"]:
        if col in out.columns:
            out[col] = out[col] * factor
    out["Adj Close"] = out["Close"]
    return out


def _drift_forecast(data: pd.DataFrame, steps: int, calendar_days: bool):
    """Simple, always-finite fallback: project the recent damped drift forward.

    Used only when the neural model can't produce a stable path. Honest about
    what it is — a trend extrapolation, not the CNN-LSTM — so the UI can say so.
    """
    close = data["Close"].dropna()
    if not isinstance(close.index, pd.DatetimeIndex):
        close.index = pd.to_datetime(close.index)
    logret = np.log(close / close.shift(1)).dropna()
    mu = float(logret.tail(60).mean()) if len(logret) else 0.0
    mu = float(np.clip(mu, -0.01, 0.01))                 # cap daily drift at +/-1%
    step_offset = pd.tseries.offsets.Day(1) if calendar_days else pd.tseries.offsets.BDay(1)
    last_date, last = close.index[-1], float(close.iloc[-1])
    dates, vals = [], []
    for _ in range(steps):
        last_date = last_date + step_offset
        last = last * float(np.exp(mu))
        dates.append(last_date)
        vals.append(last)
    return pd.Series(vals, index=pd.DatetimeIndex(dates), name="Forecast")


def _forecast_forward(data: pd.DataFrame, model, steps: int, recent: int = 90,
                      calendar_days: bool = False):
    """Iterated multi-step forecast beyond the last real day.

    The model predicts ONE day's return from a window of indicators. To go
    further out we feed each prediction back in: append a synthetic next-day row
    (close = prev * (1 + predicted return); OHLC flat, volume = recent average),
    recompute the indicators, and predict again. This is standard recursive
    forecasting — honest but imperfect: errors compound and the path drifts
    toward a smooth trend, so treat the near term (a few days) as the trustworthy
    part and the far end as a scenario, not a promise.

    Returns (forecast_series, recent_actual_series), both dated.
    """
    from sklearn.preprocessing import StandardScaler

    # Reproduce the exact training scaler (fit on the first 80%, as in training)
    # so the inputs we feed forward match what the model saw.
    df = utils.add_indicators(data).copy()
    df["target_ret"] = df["Close"].pct_change().shift(-1)
    df = df.dropna().reset_index(drop=True)
    feats_tr = df[utils.FEATURE_COLUMNS].to_numpy("float32")
    split_row = int(len(feats_tr) * 0.8)
    x_scaler = StandardScaler().fit(feats_tr[:split_row])

    work = data.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index)

    # Crypto trades every day; stocks only on business days.
    step_offset = pd.tseries.offsets.Day(1) if calendar_days else pd.tseries.offsets.BDay(1)

    future_dates, future_close = [], []
    last_date = work.index[-1]
    for _ in range(steps):
        fdf = utils.add_indicators(work).dropna(subset=utils.FEATURE_COLUMNS)
        window = fdf[utils.FEATURE_COLUMNS].to_numpy("float32")[-BACKCANDLES:]
        if len(window) < BACKCANDLES:
            break
        x = x_scaler.transform(window).reshape(1, BACKCANDLES, -1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)   # never feed NaN/inf
        r = float(model.predict(x, verbose=0).ravel()[0])
        if not np.isfinite(r):
            break                                               # stop, don't emit NaN
        r = float(np.clip(r, -0.5, 0.5))                        # no runaway single-day moves
        last_close = float(work["Close"].iloc[-1])
        if not np.isfinite(last_close):                         # seed guard
            last_close = float(work["Close"].dropna().iloc[-1])
        next_close = last_close * (1.0 + r)
        last_date = last_date + step_offset
        vol_mean = float(work["Volume"].tail(20).mean())
        if not np.isfinite(vol_mean):
            vol_mean = float(work["Volume"].iloc[-1])
        work.loc[last_date] = {
            "Open": next_close, "High": next_close, "Low": next_close,
            "Close": next_close, "Adj Close": next_close, "Volume": vol_mean,
        }
        future_dates.append(last_date)
        future_close.append(next_close)

    recent_close = data["Close"].copy()
    if not isinstance(recent_close.index, pd.DatetimeIndex):
        recent_close.index = pd.to_datetime(recent_close.index)
    recent_close = recent_close.tail(recent).rename("Current")

    # If the model produced nothing usable — zero steps, or ANY NaN/inf slipping
    # through (e.g. NaN weights) — fall back to a finite drift projection so the
    # page never shows $nan or a blank forecast.
    arr = np.asarray(future_close, dtype="float64")
    if arr.size == 0 or not np.isfinite(arr).all():
        forecast = _drift_forecast(data, steps, calendar_days)
        return forecast, recent_close, "drift"

    forecast = pd.Series(future_close, index=pd.DatetimeIndex(future_dates),
                         name="Forecast")
    return forecast, recent_close, "model"


def predict_cnn_lstm(stock: str, start, end, forecast_steps: int = 0,
                     calendar_days: bool = False) -> pd.DataFrame:
    utils.set_seed(10)
    data = utils.download_prices(stock, start, end)
    data = _adjust_ohlc(data)                    # remove split/dividend jumps
    # Drop glitch rows where the price is missing. Training already dropna's these,
    # but the forecast SEED (last close) does not — a single NaN row (as AAPL has)
    # would otherwise poison every projected day and force the drift fallback.
    data = data[data["Close"].notna()].copy()
    X_train, X_test, y_train, y_test, close_test = _make_windowed_return_data(data)

    # Sanitize before training: replace any NaN/inf and clip extremes so a single
    # bad value can't diverge the optimizer. Standardized features live near 0, so
    # +/-8 is far in the tail; returns are clipped to a generous +/-25%.
    def _san(a, lo, hi):
        return np.clip(np.nan_to_num(a, nan=0.0, posinf=hi, neginf=lo), lo, hi)
    X_train, X_test = _san(X_train, -8.0, 8.0), _san(X_test, -8.0, 8.0)
    y_train = _san(y_train, -0.25, 0.25)

    model = _build_cnn_lstm(BACKCANDLES, n_features=len(utils.FEATURE_COLUMNS))
    y_pred = utils.fit_predict(model, X_train, y_train, X_test).flatten()

    true_price = close_test * (1.0 + y_test.flatten())
    pred_price = close_test * (1.0 + y_pred)
    out = pd.DataFrame({"Test": true_price, "Pred": pred_price})
    out.attrs["metrics"] = utils.regression_metrics(y_test, y_pred)

    if forecast_steps and forecast_steps > 0:
        # If training diverged, y_pred is NaN; the forecast loop's guards will
        # trip on the first step and _forecast_forward returns the drift fallback.
        forecast, recent_close, method = _forecast_forward(
            data, model, int(forecast_steps), calendar_days=calendar_days)
        out.attrs["forecast"] = forecast
        out.attrs["recent"] = recent_close
        out.attrs["forecast_method"] = method

    return out
