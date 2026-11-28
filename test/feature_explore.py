"""
feature_explore.py — screen a BROADER set of candidate features for predictive
power, to see what's worth adding.

Method: Information Coefficient (IC)
-----------------------------------
For each feature, on each (non-overlapping) rebalance date, compute the
cross-sectional rank correlation (Spearman) between the feature and the forward
return across all stocks. A feature that ranks winners above losers has a
positive mean IC. We report:

  mean_IC  — average cross-sectional rank correlation (in %). |mean_IC| > ~2-3%
             is already useful in equities; momentum/value rarely exceed ~5-6%.
  IC_IR    — mean_IC / std(IC): consistency (an "information ratio" for the
             signal). Higher = more reliable.
  hit      — fraction of dates the IC had its dominant sign.

This is the standard quant screen: it tells you a feature's STANDALONE value
before you spend effort wiring it into the model.

Candidate features added here (beyond the current 18)
-----------------------------------------------------
  mom_252        12-month momentum
  ltr            long-term reversal (return from t-756 to t-252)
  high_52w       proximity to 52-week high (close / 252-day max)
  max_ret_21     largest daily gain last month ("lottery"/MAX effect, usually -)
  skew_63        return skewness (usually -)
  dnvol_21       downside volatility (std of negative returns)
  vol_ratio      vol_21 / vol_63 (is volatility rising?)
  illiq_21       Amihud illiquidity: mean(|ret| / dollar volume)
  mom_accel      momentum acceleration (mom_21 now minus mom_21 a month ago)
  dist_sma20     distance from the 20-day average (short trend)
plus cross-sectional ranks of the momentum-like ones.

Usage
-----
    python feature_explore.py --sp500 --start 2012-01-01 --end 2024-06-01
    python feature_explore.py --tickers AAPL,MSFT,...
    __SYNTHETIC__=1 python feature_explore.py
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
import direction_backtest as D   # brings the synthetic patch when __SYNTHETIC__

NEW_BASE = ["mom_252", "ltr", "high_52w", "max_ret_21", "skew_63",
            "dnvol_21", "mom_accel", "dist_sma20"]
NEW_XS = ["xs_mom_252", "xs_high_52w", "xs_max_ret_21"]
# Features2 additions to flag in the IC output: researched + the original-project
# indicators (MACD / volume trend) we're now screening.
RESEARCHED = ["beta_252", "idiovol_63", "xs_beta_252", "xs_idiovol_63",
              "macd_n", "macd_hist_n", "vol_trend", "xs_macd_hist_n", "xs_vol_trend"]


def _extra_ts(data: pd.DataFrame) -> pd.DataFrame:
    c = data["Close"]
    ret = c.pct_change()
    dollar_vol = (c * data["Volume"]).replace(0, np.nan)
    out = pd.DataFrame(index=data.index)
    out["mom_252"] = c.pct_change(252)
    out["ltr"] = c.shift(252) / c.shift(756) - 1.0            # 3y->1y long-term reversal
    out["high_52w"] = c / c.rolling(252).max()
    out["max_ret_21"] = ret.rolling(21).max()
    out["skew_63"] = ret.rolling(63).skew()
    neg = ret.where(ret < 0)
    out["dnvol_21"] = neg.rolling(21).std()
    out["mom_accel"] = c.pct_change(21) - (c.shift(21) / c.shift(42) - 1.0)
    out["dist_sma20"] = c / c.rolling(20).mean() - 1.0
    return out


def build_extended(tickers, start, end, horizon):
    try:
        mret = F.market_returns(start, end)
    except Exception:
        mret = None
    frames = []
    for tk in tickers:
        try:
            data = utils.download_prices(tk, start, end)
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})"); continue
        base = F._ts_features(data, mret)
        extra = _extra_ts(data)
        f = base.join(extra)
        f["ticker"] = tk
        f["fwd"] = data["Close"].pct_change(horizon).shift(-horizon)
        frames.append(f)
    if not frames:
        raise SystemExit("No tickers downloaded.")
    panel = pd.concat(frames)
    g = panel.groupby(level=0)
    for base in F.XS_BASE:
        panel[f"xs_{base}"] = g[base].rank(pct=True)
    for base in ["mom_252", "high_52w", "max_ret_21"]:
        panel[f"xs_{base}"] = g[base].rank(pct=True)
    cols = F.ALL_FEATURES + NEW_BASE + NEW_XS
    return panel.dropna(subset=["fwd"]), cols


def information_coefficient(panel, feature_cols, horizon):
    """Mean IC (%), IC_IR, and hit rate per feature, on non-overlapping dates."""
    dates = np.array(sorted(panel.index.unique()))
    sample = set(dates[::horizon])                      # non-overlapping periods
    sub = panel[panel.index.isin(sample)]

    rows = []
    for feat in feature_cols:
        d = sub[[feat, "fwd"]].dropna()
        if d.empty:
            continue
        ic = d.groupby(level=0).apply(
            lambda g: g[feat].corr(g["fwd"], method="spearman")
            if g[feat].nunique() > 2 else np.nan).dropna()
        if len(ic) < 5:
            continue
        mean_ic = ic.mean()
        rows.append({
            "feature": feat,
            "mean_IC_%": mean_ic * 100,
            "IC_IR": mean_ic / ic.std() if ic.std() else np.nan,
            "hit_%": (np.mean(ic > 0) if mean_ic >= 0 else np.mean(ic < 0)) * 100,
            "new": ("RSRCH" if feat in RESEARCHED
                    else "NEW" if feat in (NEW_BASE + NEW_XS) else ""),
        })
    board = pd.DataFrame(rows)
    board["abs_IC"] = board["mean_IC_%"].abs()
    return board.sort_values("abs_IC", ascending=False).drop(columns="abs_IC")


def run(tickers, start, end, horizon=21):
    panel, cols = build_extended(tickers, start, end, horizon)
    print(f"Panel: {len(panel):,} rows, {len(cols)} features "
          f"({len(NEW_BASE)+len(NEW_XS)} new candidates)")
    board = information_coefficient(panel, cols, horizon)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nInformation Coefficient ranking (horizon={horizon}d, "
          "non-overlapping; sorted by |mean IC|)\n")
    print(board.to_string(index=False))
    print("\nmean_IC_% is the edge per feature (sign = direction). IC_IR is "
          "consistency. A NEW feature near the top with |mean_IC| and IC_IR "
          "comparable to your current best is worth adding.")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2012-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=21)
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
    run(tickers, start, end, a.horizon)
