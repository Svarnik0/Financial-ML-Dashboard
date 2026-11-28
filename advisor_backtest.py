"""
advisor_backtest.py — "what if I had followed the Verdict?"

The Verdict page scores a name right now. This closes the loop: it replays that
exact logic through history as a single portfolio, so you can see whether
following the advisor would actually have beaten just buying and holding.

At every monthly rebalance, point-in-time (no look-ahead), for each name it:
  1. scores momentum (cross-sectional percentile), trend (vs 200-day average) and
     the market regime (benchmark vs its own 200-day average) — the same 55/25/20
     blend the Verdict uses;
  2. holds the names the advisor would rate Overweight (composite >= threshold),
     up to a cap, and nothing if none qualify (it sits in cash);
  3. sizes them by volatility targeting (more weight to calmer names);
  4. scales total exposure by the regime — full when risk-on, light when risk-off.

Returns are taken from the day AFTER each decision and charged a turnover cost, so
there is no hindsight. A second curve, "no regime gate", keeps everything except
the risk-off de-risking, to isolate how much that one rule contributes.

Sizing note: for speed across thousands of dates it uses *trailing realized*
volatility (not the trained vol model) as the risk estimate — a standard,
point-in-time proxy. Still survivorship-aware only to the extent the universe is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import utils

W_MOM, W_TREND, W_REGIME = 0.55, 0.25, 0.20   # same blend as verdict.build_verdict
SCORE_THRESHOLD = 0.30                          # "Overweight" cutoff


def _price_panel(tickers, start, end) -> pd.DataFrame:
    cols = {}
    for t in tickers:
        try:
            px = utils.download_prices(t, start, end)
            col = "Adj Close" if "Adj Close" in px.columns else "Close"
            s = px[col]
            s = s[s.notna()]
            if not isinstance(s.index, pd.DatetimeIndex):
                s.index = pd.to_datetime(s.index)
            if len(s):
                cols[t] = s
        except Exception:
            continue
    panel = pd.DataFrame(cols).sort_index().ffill()
    return panel


def _bench_series(symbol, start, end) -> pd.Series | None:
    try:
        px = utils.download_prices(symbol, start, end)
        col = "Adj Close" if "Adj Close" in px.columns else "Close"
        s = px[col].dropna()
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index)
        return s
    except Exception:
        return None


def _rebalance_dates(index: pd.DatetimeIndex):
    """Last trading day of each month present in the index."""
    periods = index.to_period("M")
    return list(pd.Series(index, index=periods).groupby(level=0).last())


def _stats(equity: pd.Series) -> dict:
    r = equity.pct_change().dropna()
    if len(r) < 2:
        return {"AnnReturn": np.nan, "AnnVol": np.nan, "Sharpe": np.nan, "MaxDD": np.nan}
    ann_ret = float(r.mean() * 252)
    ann_vol = float(r.std() * np.sqrt(252))
    sharpe = float(ann_ret / ann_vol) if ann_vol else np.nan
    dd = float((equity / equity.cummax() - 1).min())
    return {"AnnReturn": ann_ret, "AnnVol": ann_vol, "Sharpe": sharpe, "MaxDD": dd}


def run(tickers, start, end, topk=15, target_vol=15.0, cost_bps=10.0,
        benchmark=None, threshold=SCORE_THRESHOLD, riskoff_gross=0.2):
    """Backtest following the advisor. Returns a dict:
        equity   : DataFrame of equity curves (Benchmark / Advisor / Advisor no-gate)
        stats    : DataFrame of AnnReturn/AnnVol/Sharpe/MaxDD per curve
        holdings : Series of the latest suggested weights (non-zero)
        regime   : the latest regime state string
    """
    panel = _price_panel(tickers, start, end)
    if panel.shape[1] < 3 or len(panel) < 260:
        raise ValueError("Not enough history/breadth to backtest (need >=3 names, "
                         ">~1y of data).")
    rets = panel.pct_change()

    if benchmark is None:
        import verdict as V
        benchmark = "BTC-USD" if V.is_crypto(tickers[0]) else "SPY"
    bench = _bench_series(benchmark, start, end)
    if bench is None:                       # fall back to the universe's own average
        bench = panel.mean(axis=1)
    bench = bench.reindex(panel.index).ffill()

    rebal_dates = _rebalance_dates(panel.index)

    def weights_at(t, regime_gate: bool):
        hist = panel.loc[:t]
        if len(hist) < 252:
            return pd.Series(0.0, index=panel.columns), "n/a"
        mom = (hist.iloc[-21] / hist.iloc[-252] - 1).dropna()
        if len(mom) < 3:
            return pd.Series(0.0, index=panel.columns), "n/a"
        mom_score = 2 * mom.rank(pct=True) - 1
        ma200 = hist.tail(200).mean()
        trend = ((hist.iloc[-1] / ma200) - 1).clip(-0.15, 0.15) / 0.15

        bh = bench.loc[:t]
        bma = bh.tail(200).mean()
        reg = float(np.clip((bh.iloc[-1] / bma - 1) / 0.15, -1, 1)) if bma else 0.0
        state = "risk-on" if reg > 0.15 else "risk-off" if reg < -0.15 else "caution"

        comp = (W_MOM * mom_score
                + W_TREND * trend.reindex(mom_score.index)
                + W_REGIME * reg).dropna()
        hold = comp[comp >= threshold]
        if len(hold) == 0:
            return pd.Series(0.0, index=panel.columns), state
        if len(hold) > topk:
            hold = hold.sort_values(ascending=False).head(topk)

        rv = (rets.loc[:t].tail(21).std() * np.sqrt(252) * 100).reindex(hold.index)
        raw = (target_vol / rv).clip(upper=1.5).fillna(0.0)
        if raw.sum() == 0:
            return pd.Series(0.0, index=panel.columns), state
        if regime_gate:
            gross = 1.0 if reg > 0.15 else 0.6 if reg > -0.15 else riskoff_gross
        else:
            gross = 1.0
        w = raw / raw.sum() * gross
        return w.reindex(panel.columns).fillna(0.0), state

    def advisor_curve(regime_gate: bool):
        wrows, states = {}, {}
        for t in rebal_dates:
            w, state = weights_at(t, regime_gate)
            wrows[t] = w
            states[t] = state
        Wr = pd.DataFrame(wrows).T.sort_index()
        # Daily weights = last rebalance's weights, applied from the NEXT day.
        W = Wr.reindex(panel.index, method="ffill").fillna(0.0).shift(1).fillna(0.0)
        port = (rets * W).sum(axis=1)
        # Turnover cost at each rebalance.
        turn = Wr.diff().abs().sum(axis=1)
        turn.iloc[0] = Wr.iloc[0].abs().sum()
        cost = turn * cost_bps / 1e4
        for d, c in cost.items():
            if d in port.index:
                port.loc[d] -= c
        equity = (1 + port.fillna(0.0)).cumprod()
        return equity, Wr, states

    adv_eq, Wr, states = advisor_curve(regime_gate=True)
    adv_ng_eq, _, _ = advisor_curve(regime_gate=False)
    bench_ret = rets.mean(axis=1).fillna(0.0)          # equal-weight buy & hold
    bench_eq = (1 + bench_ret).cumprod()

    equity = pd.DataFrame({
        "Benchmark (equal-weight B&H)": bench_eq,
        "Advisor": adv_eq,
        "Advisor (no regime gate)": adv_ng_eq,
    }).dropna()
    equity = equity / equity.iloc[0]

    stats = pd.DataFrame({name: _stats(equity[name]) for name in equity.columns}).T

    last_w = Wr.iloc[-1]
    holdings = last_w[last_w > 0].sort_values(ascending=False)
    latest_state = states.get(rebal_dates[-1], "n/a")

    return {"equity": equity, "stats": stats, "holdings": holdings,
            "regime": latest_state, "benchmark": benchmark}


def backtest_for_ui(tickers, start, end, topk=15, target_vol=15.0, cost_bps=10.0,
                    benchmark=None, riskoff_gross=0.2):
    """Thin wrapper the dashboard calls."""
    return run(tickers, start, end, topk=topk, target_vol=target_vol,
               cost_bps=cost_bps, benchmark=benchmark, riskoff_gross=riskoff_gross)
