"""
vol_strategy.py — the three ways volatility relates to DIRECTION / movements.

Volatility can't predict the sign of a move directly, but it helps trade movements
in three testable ways. This script runs all three, pooled over a universe:

  TEST 1  Leverage effect
          Are returns and volatility changes negatively correlated, and does a
          volatility SPIKE bias the next day downward? (A weak directional tilt.)

  TEST 2  Regime-conditioned direction
          Does a momentum signal work better in CALM regimes and a mean-reversion
          signal better in TURBULENT regimes? (Volatility as a switch.)

  TEST 3  Volatility-targeted strategy
          Take ONE directional signal (momentum) and compare constant sizing vs
          sizing each bet inversely to volatility. Vol targeting should improve
          the Sharpe ratio and cut drawdowns even with identical direction calls.
          (The real payoff — better trading, not better accuracy.)

Usage
-----
    python vol_strategy.py --tickers AAPL,MSFT,GOOGL,AMZN,JPM,XOM,JNJ,PG,KO,WMT --start 2010-01-01 --end 2024-06-01
    python vol_strategy.py AAPL 2010-01-01 2024-06-01
    __SYNTHETIC__=1 python vol_strategy.py
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd

import utils

ANN = np.sqrt(252)


def _fake(stock, start, end):
    n = 2000
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    rng = np.random.default_rng(abs(hash(stock)) % 999)
    # GARCH vol + a momentum drift, so there's something for each test to find.
    omega, a, b = 3e-6, 0.08, 0.90
    sig2 = np.empty(n); r = np.empty(n); sig2[0] = omega / (1 - a - b); r[0] = 0
    mom = 0.0
    for t in range(1, n):
        sig2[t] = omega + a * r[t - 1] ** 2 + b * sig2[t - 1]
        mom = 0.95 * mom + 0.05 * r[t - 1]
        # leverage effect: shock correlated negatively with vol innovation
        z = rng.normal()
        r[t] = 0.08 * mom + np.sqrt(sig2[t]) * z - 0.3 * (sig2[t] - sig2[t - 1]) * 50
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, n).astype(float),
    }, index=idx)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


def _load(tickers, start, end) -> dict:
    out = {}
    for tk in tickers:
        try:
            out[tk] = utils.download_prices(tk, start, end)
        except Exception as e:  # noqa: BLE001
            print(f"  {tk}: skipped ({e})")
    if not out:
        raise SystemExit("No tickers downloaded.")
    return out


# --------------------------------------------------------------------------- #
# TEST 1 — leverage effect
# --------------------------------------------------------------------------- #
def test_leverage(data_by_tk):
    corrs, spike_next, normal_next = [], [], []
    for data in data_by_tk.values():
        c = data["Close"]
        ret = c.pct_change()
        rv = ret.rolling(10).std()
        dvol = rv.diff()
        df = pd.DataFrame({"ret": ret, "dvol": dvol})
        df["ret_next"] = df["ret"].shift(-1)
        df = df.dropna()
        corrs.append(df["ret"].corr(df["dvol"]))
        thr = df["dvol"].quantile(0.90)                 # top-decile vol jump
        spike_next.extend(df.loc[df["dvol"] >= thr, "ret_next"].tolist())
        normal_next.extend(df.loc[df["dvol"] < thr, "ret_next"].tolist())
    print("\n=== TEST 1: Leverage effect ===")
    print(f"corr(return, vol-change): {np.mean(corrs):+.3f}  "
          "(negative = vol rises as price falls)")
    print(f"next-day mean return after a vol SPIKE : {np.mean(spike_next)*100:+.3f}%")
    print(f"next-day mean return otherwise         : {np.mean(normal_next)*100:+.3f}%")
    print("A more-negative spike row = a (weak) downward tilt after volatility jumps.")


# --------------------------------------------------------------------------- #
# TEST 2 — regime-conditioned direction
# --------------------------------------------------------------------------- #
def test_regimes(data_by_tk, horizon=5):
    rows = []
    for data in data_by_tk.values():
        c = data["Close"]
        ret = c.pct_change()
        rv = ret.rolling(21).std()
        regime = (rv > rv.rolling(252, min_periods=60).median()).map(
            {True: "turbulent", False: "calm"})
        fwd = c.pct_change(horizon).shift(-horizon)
        mom = np.sign(c.pct_change(10))        # momentum signal
        rev = -np.sign(c.pct_change(5))        # reversion signal
        df = pd.DataFrame({"regime": regime, "fwd": fwd, "mom": mom, "rev": rev}).dropna()
        for reg in ("calm", "turbulent"):
            sub = df[df["regime"] == reg]
            if len(sub) < 50:
                continue
            mom_hit = np.mean(np.sign(sub["fwd"]) == sub["mom"])
            rev_hit = np.mean(np.sign(sub["fwd"]) == sub["rev"])
            rows.append({"regime": reg, "momentum_hit": mom_hit, "reversion_hit": rev_hit})
    board = pd.DataFrame(rows).groupby("regime").mean()
    print("\n=== TEST 2: Regime-conditioned direction (hit rate vs 0.50) ===")
    print(board.round(4).to_string())
    print("Hypothesis: momentum > 0.50 in calm, reversion > 0.50 in turbulent.")


# --------------------------------------------------------------------------- #
# TEST 3 — volatility-targeted strategy
# --------------------------------------------------------------------------- #
def _perf(daily_ret: pd.Series) -> dict:
    daily_ret = daily_ret.dropna()
    ann_ret = daily_ret.mean() * 252
    ann_vol = daily_ret.std() * ANN
    sharpe = ann_ret / ann_vol if ann_vol else np.nan
    curve = (1 + daily_ret).cumprod()
    dd = (curve / curve.cummax() - 1).min()
    return {"AnnReturn": ann_ret, "AnnVol": ann_vol, "Sharpe": sharpe, "MaxDD": dd}


def test_vol_targeting(data_by_tk, target_ann_vol=0.15, cap=3.0):
    const_rets, scaled_rets = [], []
    for data in data_by_tk.values():
        c = data["Close"]
        ret = c.pct_change()
        signal = np.sign(c.pct_change(50)).shift(1)        # momentum, lagged (no look-ahead)
        vol = ret.rolling(21).std().shift(1)               # trailing vol, lagged
        target_daily = target_ann_vol / ANN
        scale = (target_daily / vol).clip(upper=cap)
        const_rets.append((signal * ret).rename(None))
        scaled_rets.append((signal * scale * ret).rename(None))
    # Equal-weight portfolio across tickers.
    const = pd.concat(const_rets, axis=1).mean(axis=1)
    scaled = pd.concat(scaled_rets, axis=1).mean(axis=1)
    board = pd.DataFrame({"constant sizing": _perf(const),
                          "vol-targeted sizing": _perf(scaled)}).T
    print("\n=== TEST 3: Volatility-targeted strategy (momentum signal) ===")
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(board.to_string())
    print("Same direction calls; vol targeting should raise Sharpe and shrink MaxDD.")


def run(tickers, start, end):
    print(f"Loading {len(tickers)} tickers…")
    data_by_tk = _load(tickers, start, end)
    test_leverage(data_by_tk)
    test_regimes(data_by_tk)
    test_vol_targeting(data_by_tk)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2010-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    a = p.parse_args()
    start = a.start_flag or a.start
    end = a.end_flag or a.end
    tickers = ([t.strip().upper() for t in a.tickers.split(",")] if a.tickers
               else [a.stock])
    run(tickers, start, end)
