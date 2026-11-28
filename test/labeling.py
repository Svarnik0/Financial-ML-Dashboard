"""
labeling.py — triple-barrier labeling (Lopez de Prado, *Advances in Financial
Machine Learning*, ch. 3).

The problem with the current target
-----------------------------------
The models so far predict the fixed-1-day-ahead return. That horizon is
arbitrary: a move that takes 3 days to play out is mislabeled, and every day is
treated as equally important regardless of volatility. Triple-barrier labeling
fixes this by asking a trading-relevant question instead:

  Starting today, over the next `max_h` days, does the price first rise by a
  volatility-scaled profit target (+1), fall by a volatility-scaled stop (-1),
  or neither within the horizon (time-out)?

Because the barriers scale with recent volatility, the SAME label means the same
thing in calm and turbulent periods — which fixed-return labels don't.

What this module provides
-------------------------
* get_daily_vol   — EWMA of returns, the standard volatility estimate.
* triple_barrier  — the labels themselves, plus which barrier was hit and the
                    realized return at the touch.
* make_tb_dataset — features (shared indicator set) + a binary up/down target
                    derived from the barrier touch, ready for a classifier.
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import utils


def get_daily_vol(close: pd.Series, span: int = 20) -> pd.Series:
    """Exponentially-weighted daily return volatility (Lopez de Prado getDailyVol)."""
    ret = close.pct_change()
    return ret.ewm(span=span).std()


def triple_barrier(close: pd.Series, vol: pd.Series,
                   pt_mult: float = 1.5, sl_mult: float = 1.5,
                   max_h: int = 10) -> pd.DataFrame:
    """Label each day by which barrier is touched first within `max_h` days.

    Parameters
    ----------
    close   : price series (use Close or Adj Close)
    vol     : daily volatility series (same index) setting barrier width
    pt_mult : profit-taking barrier = +pt_mult * vol
    sl_mult : stop-loss barrier     = -sl_mult * vol
    max_h   : vertical (time) barrier, in trading days

    Returns a DataFrame indexed like `close` with:
      label   : +1 profit barrier first, -1 stop barrier first, 0 time-out
      ret     : realized return at the touch (or at the time barrier)
      touched : 'pt' | 'sl' | 'time'
      bin     : 1 if ret > 0 else 0   (binary up/down target for classifiers)
    The last `max_h` rows can't be fully labeled and are returned as NaN.
    """
    c = close.to_numpy(dtype="float64")
    v = vol.to_numpy(dtype="float64")
    n = len(c)
    label = np.full(n, np.nan)
    ret = np.full(n, np.nan)
    touched = np.array([None] * n, dtype=object)

    for i in range(n):
        if i + max_h >= n or not np.isfinite(v[i]) or v[i] <= 0:
            continue
        up = c[i] * (1 + pt_mult * v[i])
        dn = c[i] * (1 - sl_mult * v[i])
        window = c[i + 1: i + max_h + 1]

        hit_up = np.where(window >= up)[0]
        hit_dn = np.where(window <= dn)[0]
        t_up = hit_up[0] if hit_up.size else np.inf
        t_dn = hit_dn[0] if hit_dn.size else np.inf

        if t_up < t_dn:
            j = int(t_up); label[i] = 1; touched[i] = "pt"
        elif t_dn < t_up:
            j = int(t_dn); label[i] = -1; touched[i] = "sl"
        else:  # neither touched -> time barrier
            j = max_h - 1; label[i] = 0; touched[i] = "time"
        ret[i] = c[i + 1 + j] / c[i] - 1.0

    out = pd.DataFrame({"label": label, "ret": ret, "touched": touched},
                       index=close.index)
    out["bin"] = (out["ret"] > 0).astype("float")
    out.loc[out["label"].isna(), "bin"] = np.nan
    return out


def make_tb_frame(data: pd.DataFrame, pt_mult: float = 1.5, sl_mult: float = 1.5,
                  max_h: int = 10) -> pd.DataFrame:
    """DATE-INDEXED frame of features + triple-barrier target, cleaned.

    Columns: FEATURE_COLUMNS + ['bin', 'label', 'ret', 'touched', 'Close'].
    Keeping the DatetimeIndex lets us pool several tickers and split by date.
    """
    df = utils.add_indicators(data).copy()
    vol = get_daily_vol(df["Close"])
    tb = triple_barrier(df["Close"], vol, pt_mult, sl_mult, max_h)
    joined = df.join(tb)
    cols = list(utils.FEATURE_COLUMNS) + ["bin", "label", "ret", "touched", "Close"]
    return joined.dropna(subset=utils.FEATURE_COLUMNS + ["bin"])[cols]


def make_tb_dataset(data: pd.DataFrame, pt_mult: float = 1.5, sl_mult: float = 1.5,
                    max_h: int = 10):
    """Features + triple-barrier binary target, aligned and cleaned.

    Returns X, y(bin 0/1), close, feature_names, meta(DataFrame of label/ret/touched).
    """
    joined = make_tb_frame(data, pt_mult, sl_mult, max_h)
    X = joined[utils.FEATURE_COLUMNS].to_numpy(dtype="float32")
    y = joined["bin"].to_numpy(dtype="int32")
    close = joined["Close"].to_numpy(dtype="float32")
    meta = joined[["label", "ret", "touched"]].reset_index(drop=True)
    return X, y, close, list(utils.FEATURE_COLUMNS), meta
