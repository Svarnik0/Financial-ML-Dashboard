"""
vol_model.py — predict forward realized VOLATILITY (not direction).

Why this is the idea most likely to work
----------------------------------------
Direction is ~efficient, but volatility is strongly autocorrelated: calm days
cluster, turbulent days cluster (the ARCH effect). So a model forecasting the
next H-day realized volatility can genuinely beat a naive baseline — a positive
out-of-sample R², which we never got for direction.

Target
------
Forward realized volatility = std of daily returns over the NEXT H days.

Baselines it must beat
----------------------
* persistence : next vol = current trailing H-day realized vol
* ewma        : next vol = EWMA(returns) volatility
Volatility is so persistent that these baselines are already decent — beating
them is the real test.

Usage
-----
    python vol_model.py AAPL 2010-01-01 2024-06-01 --horizon 5
    __SYNTHETIC__=1 python vol_model.py      # offline test on GARCH-like data
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error

import utils


_N = 2000
_IDX = pd.date_range("2010-01-01", periods=_N, freq="B")
_CACHE = {}


def _garch_like(n, rng):
    """GARCH(1,1)-ish returns + their latent vol, for the self-test.

    ~1.2% daily vol: unconditional variance = 3e-6/0.02 = 1.5e-4 -> vol ~ 0.0122.
    """
    omega, alpha, beta = 3e-6, 0.08, 0.90
    sig2 = np.empty(n); r = np.empty(n); sig2[0] = omega / (1 - alpha - beta)
    r[0] = np.sqrt(sig2[0]) * rng.normal()
    for t in range(1, n):
        sig2[t] = omega + alpha * r[t - 1] ** 2 + beta * sig2[t - 1]
        r[t] = np.sqrt(sig2[t]) * rng.normal()
    return r, np.sqrt(sig2)


def _fake(stock, start, end):
    if "r" not in _CACHE:
        r, vol = _garch_like(_N, np.random.default_rng(7))
        _CACHE["r"], _CACHE["vol"] = r, vol
    r, vol = _CACHE["r"], _CACHE["vol"]
    rng = np.random.default_rng(abs(hash(stock)) % 999)
    if stock == "^VIX":
        # VIX ~ the TRUE latent vol, annualized %, plus a little noise -> a strong
        # (but imperfect) predictor of realized vol, as in real markets.
        close = vol * np.sqrt(252) * 100 * (1 + rng.normal(0, 0.05, _N))
    else:
        close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, _N).astype(float),
    }, index=_IDX)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


VOL_FEATURES = ["rv5", "rv10", "rv21", "abs_ret", "ret1", "hl_range", "volume_z"]
VIX_FEATURES = ["vix", "vix_chg", "vix_rv_gap"]


def fetch_vix(start, end):
    """VIX close (implied vol). Returns None if it can't be fetched."""
    try:
        return utils.download_prices("^VIX", start, end)["Close"]
    except Exception:
        return None


def make_vol_dataset(data: pd.DataFrame, horizon: int = 5, vix: pd.Series | None = None):
    df = utils.add_indicators(data).copy()
    ret = df["Close"].pct_change()
    df["rv5"] = ret.rolling(5).std()
    df["rv10"] = ret.rolling(10).std()
    df["rv21"] = ret.rolling(21).std()
    df["abs_ret"] = ret.abs()

    feats = list(VOL_FEATURES)
    if vix is not None:
        v = vix.reindex(df.index).ffill()
        # VIX is annualized % (18 => 18%); convert to a daily-vol scale (/100/sqrt(252))
        # so it is comparable to realized vol and to the 'gap' feature below.
        vix_daily = v / 100.0 / np.sqrt(252)
        df["vix"] = vix_daily
        df["vix_chg"] = vix_daily.pct_change()
        df["vix_rv_gap"] = vix_daily - df["rv21"]   # implied minus realized (risk premium)
        feats = feats + VIX_FEATURES

    # Target: realized vol over the NEXT `horizon` days.
    df["target_vol"] = ret.rolling(horizon).std().shift(-horizon)
    # Baselines, known at prediction time:
    df["persist"] = ret.rolling(horizon).std()                 # trailing H-day vol
    df["ewma"] = ret.ewm(span=horizon).std()

    df = df.dropna(subset=feats + ["target_vol", "persist", "ewma"])
    X = df[feats].to_numpy("float32")
    y = df["target_vol"].to_numpy("float32")
    return (X, y, df["persist"].to_numpy("float32"),
            df["ewma"].to_numpy("float32"), feats, df.index)


def _make_regressor():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                            subsample=0.8, colsample_bytree=0.8, random_state=10, n_jobs=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=400, max_depth=4,
                                             learning_rate=0.03, random_state=10)


def predict_vol_series(stock, start, end, horizon=5, use_vix=True):
    """Train on the first 80%, predict the rest; return an annualized-% frame of
    Actual vs Predicted vs Persistence for charting, plus the latest forecast.

    Returns (frame, next_forecast_pct, used_vix).
    """
    data = utils.download_prices(stock, start, end)
    vix = fetch_vix(start, end) if use_vix else None
    X, y, persist, ewma, feats, idx = make_vol_dataset(data, horizon, vix)

    split = int(len(X) * 0.8)
    model = _make_regressor(); model.fit(X[:split], y[:split])
    pred = model.predict(X[split:])

    ann = np.sqrt(252) * 100.0   # daily vol -> annualized %
    frame = pd.DataFrame({
        "Actual": y[split:] * ann,
        "Predicted": pred * ann,
        "Persistence": persist[split:] * ann,
    }, index=idx[split:])
    next_forecast = float(model.predict(X[-1:])[0] * ann)
    return frame, next_forecast, (vix is not None)


def forecast_vol_curve(stock, start, end, horizons=(5, 10, 21, 42, 63), use_vix=True):
    """Forward volatility term structure: the model's genuine forecast of the
    realized vol over the NEXT h days, for several horizons h.

    Unlike price, volatility is strongly autocorrelated, so these forward numbers
    are meaningful (not a persistence echo). For each horizon the model is fit on
    all available history and asked for the one value it has never seen — the move
    size starting today. Persistence (trailing h-day realized vol) is returned
    alongside as the honest baseline to compare against.

    Returns (curve_df indexed by horizon with Forecast/Persistence in annualized
    %, used_vix).
    """
    data = utils.download_prices(stock, start, end)
    vix = fetch_vix(start, end) if use_vix else None
    ann = np.sqrt(252) * 100.0
    rows = []
    for h in horizons:
        X, y, persist, ewma, feats, idx = make_vol_dataset(data, h, vix)
        if len(X) < 50:
            continue
        model = _make_regressor()
        model.fit(X, y)                      # all history -> forward point estimate
        rows.append({
            "Horizon": h,
            "Forecast": float(model.predict(X[-1:])[0] * ann),
            "Persistence": float(persist[-1] * ann),
        })
    curve = pd.DataFrame(rows).set_index("Horizon")
    return curve, (vix is not None)


def run(stock, start, end, horizon=5, n_splits=5, use_vix=True):
    data = utils.download_prices(stock, start, end)
    vix = fetch_vix(start, end) if use_vix else None
    X, y, persist, ewma, feats, idx = make_vol_dataset(data, horizon, vix)
    print(f"Features: {len(feats)} ({'with VIX' if vix is not None else 'no VIX'})")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for k, (tr, te) in enumerate(tscv.split(X), 1):
        tr = tr[:-horizon] if len(tr) > horizon else tr   # purge overlap
        m = _make_regressor(); m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        rows.append({
            "fold": k,
            "R2_model": r2_score(y[te], pred),
            "R2_persist": r2_score(y[te], persist[te]),
            "R2_ewma": r2_score(y[te], ewma[te]),
            "RMSE_model": np.sqrt(mean_squared_error(y[te], pred)),
            "RMSE_persist": np.sqrt(mean_squared_error(y[te], persist[te])),
        })
    board = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nVolatility forecast — {stock} {start}->{end} (horizon={horizon}d, {n_splits} folds)\n")
    print(board.to_string(index=False))
    print(f"\nMean R2: model={board.R2_model.mean():.3f}  "
          f"persistence={board.R2_persist.mean():.3f}  ewma={board.R2_ewma.mean():.3f}")
    better = board.R2_model.mean() > max(board.R2_persist.mean(), board.R2_ewma.mean())
    print("Positive R2 (unlike direction!) means volatility IS forecastable. "
          f"Model beats both baselines: {better}.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2010-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--no-vix", dest="no_vix", action="store_true",
                   help="exclude VIX features (technical only)")
    a = p.parse_args()
    run(a.stock, a.start, a.end, a.horizon, a.splits, use_vix=not a.no_vix)
