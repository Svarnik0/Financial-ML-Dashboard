"""
features2.py — expanded feature engineering for direction, with CROSS-SECTIONAL
ranks.

Why cross-sectional
-------------------
Predicting whether a stock goes up tomorrow is ~efficient. Predicting whether it
will OUTPERFORM its peers is more tractable — cross-sectional momentum (winners
keep winning relative to losers) is one of the most robust effects in finance.
So besides per-stock (time-series) features, we add, for each day, the stock's
PERCENTILE RANK of each feature across the universe. Those ranks are usually
more predictive of relative performance than the raw values.

What it builds
--------------
A pooled panel: one row per (date, ticker) with:
  * time-series features (momentum at several horizons, 12-1 momentum, short
    reversal, volatility, distance from moving averages, RSI, volume),
  * their cross-sectional percentile ranks (xs_*),
  * fwd      — the next-`horizon`-day return (regression target),
  * fwd_rank — that return's cross-sectional percentile (for relative targets).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import utils

# Time-series (per-stock) features
TS_FEATURES = [
    "mom_21", "mom_63", "mom_126", "mom_252_21", "rev_1", "rev_5",
    "vol_21", "vol_63", "dist_sma50", "dist_sma200", "rsi", "volume_z",
    "illiq_21",     # Amihud illiquidity — best standalone IC in the first screen
    # --- researched additions that survived the IC + selection screen ---
    "beta_252",     # low-beta / betting-against-beta (regime-dependent sign)
    "idiovol_63",   # idiosyncratic volatility — strong IC, selected 3/5 folds
    # --- original-project indicators (MACD + volume trend), to be IC-screened ---
    "macd_n",       # MACD line / price (original 12/26/9 MACD)
    "macd_hist_n",  # MACD histogram / price
    "vol_trend",    # 5d/21d average-volume ratio (volume trend)
    # NOTE: fip_id (Frog-in-the-Pan) and cv_dvol_21 were tested and DROPPED —
    # fip_id was a dud (IC_IR -0.08, never selected) and cv_dvol_21 marginal.
]
# Which of them also get a cross-sectional rank (the relative-strength ones)
XS_BASE = ["mom_21", "mom_63", "mom_252_21", "rev_5", "vol_21", "dist_sma200",
           "illiq_21", "beta_252", "idiovol_63", "macd_hist_n", "vol_trend"]
XS_FEATURES = [f"xs_{f}" for f in XS_BASE]

ALL_FEATURES = TS_FEATURES + XS_FEATURES


def market_returns(start, end) -> pd.Series:
    """Daily returns of a broad-market proxy (SPY), for beta / idiosyncratic vol."""
    return utils.download_prices("SPY", start, end)["Close"].pct_change()


def _ts_features(data: pd.DataFrame, market_ret: pd.Series | None = None) -> pd.DataFrame:
    c = data["Close"]
    ret = c.pct_change()
    out = pd.DataFrame(index=data.index)
    out["mom_21"] = c.pct_change(21)
    out["mom_63"] = c.pct_change(63)
    out["mom_126"] = c.pct_change(126)
    out["mom_252_21"] = c.shift(21) / c.shift(252) - 1.0      # classic 12-1 momentum
    out["rev_1"] = ret                                        # 1-day reversal
    out["rev_5"] = c.pct_change(5)                            # 1-week reversal
    out["vol_21"] = ret.rolling(21).std()
    out["vol_63"] = ret.rolling(63).std()
    out["dist_sma50"] = c / c.rolling(50).mean() - 1.0
    out["dist_sma200"] = c / c.rolling(200).mean() - 1.0
    out["rsi"] = utils.rsi(c, 15)          # length 15 to match the original project
    vol = data["Volume"]
    out["volume_z"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
    # Amihud illiquidity: average of |return| / dollar-volume over 21 days
    # (scaled for readable magnitudes; scale is irrelevant to tree models).
    dollar_vol = (c * vol).replace(0, np.nan)
    out["illiq_21"] = (ret.abs() / dollar_vol).rolling(21).mean() * 1e9

    # --- original-project indicators: MACD + volume trend ------------------- #
    # Same 12/26/9 MACD the original LSTM_MACD used, NORMALISED by price so it is
    # comparable across stocks (a $500 name has a bigger raw MACD than a $50 one).
    macd_line, signal_line, hist = utils.macd(c)
    out["macd_n"] = macd_line / c
    out["macd_hist_n"] = hist / c
    # Volume trend / change: short vs long average volume (is volume picking up?).
    out["vol_trend"] = vol.rolling(5).mean() / vol.rolling(21).mean()

    # --- researched additions ---------------------------------------------- #
    # Beta and idiosyncratic volatility vs the market (need a market series).
    if market_ret is not None:
        m = market_ret.reindex(out.index)
        cov = ret.rolling(252).cov(m)
        var = m.rolling(252).var()
        out["beta_252"] = cov / var
        resid = ret - out["beta_252"] * m          # market-neutral residual
        out["idiovol_63"] = resid.rolling(63).std()
    else:
        out["beta_252"] = np.nan
        out["idiovol_63"] = np.nan
    return out


def build_panel(tickers, start, end, horizon: int = 5) -> pd.DataFrame:
    try:
        mret = market_returns(start, end)          # SPY, for beta / idio-vol
    except Exception as e:  # noqa: BLE001
        print(f"  (market proxy SPY unavailable: {e}; beta/idiovol disabled)")
        mret = None
    frames = []
    for tk in tickers:
        try:
            data = utils.download_prices(tk, start, end)
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})"); continue
        f = _ts_features(data, mret)
        f["ticker"] = tk
        f["fwd"] = data["Close"].pct_change(horizon).shift(-horizon)
        f["ret_fwd1"] = data["Close"].pct_change().shift(-1)   # next-day return for P&L
        frames.append(f)
    if not frames:
        raise SystemExit("No tickers downloaded.")

    panel = pd.concat(frames)
    # Cross-sectional percentile ranks, computed within each date.
    g = panel.groupby(level=0)
    for base in XS_BASE:
        panel[f"xs_{base}"] = g[base].rank(pct=True)
    panel["fwd_rank"] = panel.groupby(level=0)["fwd"].rank(pct=True)

    return panel.dropna(subset=ALL_FEATURES + ["fwd"])
