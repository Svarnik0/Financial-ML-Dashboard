"""
direction_backtest.py — cross-sectional, long-biased direction strategy.

The reframe that stops us fighting the drift:
  Instead of "will this stock go up?" (efficient), ask "which stocks will
  OUTPERFORM the others?" Each day the model scores every stock from the
  expanded feature set (features2), we rank them, and we tilt toward the top.

Strategies evaluated, walk-forward and net of costs:
  * benchmark        : equal-weight all tickers (buy & hold the universe)
  * long-only top-K  : hold the K highest-scored names (always invested ->
                       captures the drift, just tilted toward predicted winners)
  * long-short       : long top-K, short bottom-K (market-neutral-ish)

Purged: an embargo of `horizon` days separates train and test so the
forward-looking label can't leak.

Usage
-----
    python direction_backtest.py --tickers AAPL,MSFT,GOOGL,AMZN,JPM,XOM,JNJ,PG,KO,WMT --start 2010-01-01 --end 2024-06-01
    python direction_backtest.py --tickers ... --topk 3 --cost-bps 5 --horizon 21
    __SYNTHETIC__=1 python direction_backtest.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import utils
import features2 as F

ANN = np.sqrt(252)


def _fake(stock, start, end):
    """Each ticker gets a PERSISTENT drift, so cross-sectional momentum has signal
    (winners keep winning) — the thing the real test is checking for."""
    n = 1800
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    sd = abs(hash(stock)) % 999
    rng = np.random.default_rng(sd)
    drift = (sd % 7 - 3) * 0.0004                      # ticker-specific persistent drift
    slow = 0.0003 * np.sin(np.arange(n) / 120 + sd)    # slow regime wobble
    close = 100 * np.exp(np.cumsum(drift + slow + rng.normal(0, 0.012, n)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, n).astype(float),
    }, index=idx)


if os.environ.get("__SYNTHETIC__"):
    utils.download_prices = _fake


def _make_regressor():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03,
                            subsample=0.8, colsample_bytree=0.8, random_state=10, n_jobs=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=300, max_depth=4,
                                             learning_rate=0.03, random_state=10)


def _perf(daily: pd.Series) -> dict:
    daily = daily.dropna()
    if daily.empty:
        return {"AnnReturn": np.nan, "AnnVol": np.nan, "Sharpe": np.nan, "MaxDD": np.nan}
    ar = daily.mean() * 252
    av = daily.std() * ANN
    curve = (1 + daily).cumprod()
    return {"AnnReturn": ar, "AnnVol": av, "Sharpe": ar / av if av else np.nan,
            "MaxDD": (curve / curve.cummax() - 1).min()}


def backtest_for_ui(tickers, start, end, horizon=21, topk=30, cost_bps=10.0,
                    rebal=21, n_splits=5):
    """Run the long-only / long-short / benchmark backtest and return objects the
    dashboard can plot: (board, equity_curves, latest_picks, importances).

    board          : DataFrame of AnnReturn/AnnVol/Sharpe/MaxDD per strategy
    equity_curves  : DataFrame (date-indexed) of cumulative growth of $1
    latest_picks   : DataFrame of the most recent rebalance's top-K names + scores
    importances    : Series of mean feature importances
    """
    import features2 as F
    panel = F.build_panel(tickers, start, end, horizon)
    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    # Clamp top-K to the universe: long-short needs top-K AND bottom-K distinct
    # names, so a 40-stock universe can't support top-30 (that was the NaN bug).
    typical = int(panel.groupby(level=0).size().median())
    topk = max(1, min(topk, typical // 2))
    bench, longonly, longshort = [], [], []
    prev_lo, prev_ls, cur_lo, cur_ls, since = {}, {}, {}, {}, 0
    importances = np.zeros(len(F.ALL_FEATURES)); n_models = 0
    latest_picks = None

    for k in range(1, n_splits + 1):
        cut = init * k
        tr = panel[panel.index.isin(set(dates[: max(0, cut - horizon)]))]
        test_dates = [d for d in dates[cut: cut + init]]
        if tr["fwd"].nunique() < 5 or not test_dates:
            continue
        model = _make_regressor()
        model.fit(tr[F.ALL_FEATURES].to_numpy("float32"), tr["fwd"].to_numpy("float32"))
        imp = getattr(model, "feature_importances_", None)
        if imp is not None:
            importances += imp; n_models += 1
        for d in test_dates:
            day = panel[panel.index == d]
            if len(day) < 2 * topk:
                continue
            r = day.set_index("ticker")["ret_fwd1"]
            bench.append((d, r.mean()))
            if since % rebal == 0:
                pred = model.predict(day[F.ALL_FEATURES].to_numpy("float32"))
                day = day.assign(score=pred).sort_values("score", ascending=False)
                longs = day.head(topk)["ticker"].tolist()
                shorts = day.tail(topk)["ticker"].tolist()
                cur_lo = {t: 1.0 / topk for t in longs}
                cur_ls = {**{t: 1.0 / topk for t in longs},
                          **{t: -1.0 / topk for t in shorts}}
                c_lo = _turnover_cost(prev_lo, cur_lo, cost_bps); prev_lo = cur_lo
                c_ls = _turnover_cost(prev_ls, cur_ls, cost_bps); prev_ls = cur_ls
                latest_picks = day.head(topk)[["ticker", "score"]].reset_index(drop=True)
            else:
                c_lo = c_ls = 0.0
            since += 1
            longonly.append((d, sum(w * r.get(t, 0.0) for t, w in cur_lo.items()) - c_lo))
            longshort.append((d, sum(w * r.get(t, 0.0) for t, w in cur_ls.items()) - c_ls))

    def _s(x):
        return pd.Series(dict(x)).sort_index()

    series = {"Benchmark": _s(bench), f"Long-only top-{topk}": _s(longonly),
              f"Long-short top/bottom-{topk}": _s(longshort)}
    board = pd.DataFrame({name: _perf(s) for name, s in series.items()}).T
    equity = pd.DataFrame({name: (1 + s).cumprod() for name, s in series.items()})
    imp_series = (pd.Series(importances / n_models, index=F.ALL_FEATURES)
                  .sort_values(ascending=False) if n_models else pd.Series(dtype=float))
    return board, equity, latest_picks, imp_series


def _turnover_cost(prev_w: dict, new_w: dict, cost_bps: float) -> float:
    names = set(prev_w) | set(new_w)
    to = sum(abs(new_w.get(n, 0.0) - prev_w.get(n, 0.0)) for n in names)
    return cost_bps / 1e4 * to


def run(tickers, start, end, horizon=21, topk=3, cost_bps=5.0, n_splits=5, tilt=1.0,
        rebal=21, min_confidence=0.0):
    panel = F.build_panel(tickers, start, end, horizon)
    dates = np.array(sorted(panel.index.unique()))
    init = len(dates) // (n_splits + 1)
    print(f"Panel: {len(panel):,} rows, {len(dates)} days, {len(tickers)} tickers, "
          f"{len(F.ALL_FEATURES)} features")

    bench, longonly, longshort, tiltpf = [], [], [], []
    conf_pf, breadth = [], []           # confidence-filtered strategy + its holding count
    importances = np.zeros(len(F.ALL_FEATURES))
    n_models = 0
    # Held weights carry across days; we only re-trade (and pay costs) on
    # rebalance days. Trading a 21-day signal every day was the turnover trap.
    prev_lo, prev_ls, prev_tilt, prev_conf = {}, {}, {}, {}
    cur_lo, cur_ls, cur_tilt, cur_conf = {}, {}, {}, {}
    since = 0

    for k in range(1, n_splits + 1):
        cut = init * k
        train_dates = set(dates[: max(0, cut - horizon)])      # embargo = horizon
        test_dates = [d for d in dates[cut: cut + init]]
        tr = panel[panel.index.isin(train_dates)]
        if tr["fwd"].nunique() < 5 or not test_dates:
            continue
        model = _make_regressor()
        model.fit(tr[F.ALL_FEATURES].to_numpy("float32"), tr["fwd"].to_numpy("float32"))
        imp = getattr(model, "feature_importances_", None)
        if imp is not None:
            importances += imp; n_models += 1

        for d in test_dates:
            day = panel[panel.index == d]
            if len(day) < 2 * topk:
                continue
            r = day.set_index("ticker")["ret_fwd1"]
            bench.append((d, r.mean()))                    # equal-weight reference

            if since % rebal == 0:                         # --- rebalance day ---
                pred = model.predict(day[F.ALL_FEATURES].to_numpy("float32"))
                day = day.assign(score=pred).sort_values("score", ascending=False)
                longs = day.head(topk)["ticker"].tolist()
                shorts = day.tail(topk)["ticker"].tolist()
                cur_lo = {t: 1.0 / topk for t in longs}
                cur_ls = {**{t: 1.0 / topk for t in longs},
                          **{t: -1.0 / topk for t in shorts}}
                rank = day["score"].rank(pct=True)
                w = (1.0 / len(day)) * (1 + tilt * (2 * rank - 1))
                w = w.clip(lower=0.0); w = w / w.sum()
                cur_tilt = dict(zip(day["ticker"], w))
                # Confidence filter: hold ONLY names whose score percentile clears
                # the threshold. Higher threshold -> fewer, higher-conviction names.
                conf_names = day.loc[rank.values >= min_confidence, "ticker"].tolist()
                cur_conf = {t: 1.0 / len(conf_names) for t in conf_names} if conf_names else {}
                breadth.append(len(conf_names))
                c_lo = _turnover_cost(prev_lo, cur_lo, cost_bps); prev_lo = cur_lo
                c_ls = _turnover_cost(prev_ls, cur_ls, cost_bps); prev_ls = cur_ls
                c_tl = _turnover_cost(prev_tilt, cur_tilt, cost_bps); prev_tilt = cur_tilt
                c_cf = _turnover_cost(prev_conf, cur_conf, cost_bps); prev_conf = cur_conf
            else:                                          # --- hold day, no trading ---
                c_lo = c_ls = c_tl = c_cf = 0.0
            since += 1

            # P&L from HELD weights on this day's returns (missing names -> 0)
            longonly.append((d, sum(wt * r.get(t, 0.0) for t, wt in cur_lo.items()) - c_lo))
            longshort.append((d, sum(wt * r.get(t, 0.0) for t, wt in cur_ls.items()) - c_ls))
            tiltpf.append((d, sum(wt * r.get(t, 0.0) for t, wt in cur_tilt.items()) - c_tl))
            conf_pf.append((d, sum(wt * r.get(t, 0.0) for t, wt in cur_conf.items()) - c_cf))

    def _series(x):
        return pd.Series(dict(x)).sort_index()

    rows = {
        "benchmark (equal-weight)": _perf(_series(bench)),
        f"long-only top-{topk}": _perf(_series(longonly)),
        f"long-short top/bottom-{topk}": _perf(_series(longshort)),
        f"diversified tilt (x{tilt})": _perf(_series(tiltpf)),
    }
    if min_confidence > 0:
        avg_breadth = np.mean(breadth) if breadth else 0
        rows[f"confidence>={min_confidence:.2f} (~{avg_breadth:.0f} names)"] = \
            _perf(_series(conf_pf))
    board = pd.DataFrame(rows).T
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nCross-sectional walk-forward (horizon={horizon}d, cost={cost_bps}bps, "
          f"rebalance every {rebal}d)\n")
    print(board.to_string())
    if min_confidence > 0:
        print(f"\nConfidence filter holds names with score percentile >= "
              f"{min_confidence:.2f} (avg {np.mean(breadth):.0f} names/day). Raise it "
              "to trade fewer, higher-conviction names.")

    if n_models:
        imp = pd.Series(importances / n_models, index=F.ALL_FEATURES).sort_values(ascending=False)
        print("\nTop features (mean importance):")
        print(imp.head(8).to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nWhat to look for: long-only top-K beating the benchmark's Sharpe means "
          "the cross-sectional signal adds value while staying invested (no drift fight).")
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2010-01-01")
    p.add_argument("end", nargs="?", default="2024-06-01")
    p.add_argument("--tickers", default=None)
    p.add_argument("--start", dest="start_flag", default=None)
    p.add_argument("--end", dest="end_flag", default=None)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--cost-bps", dest="cost_bps", type=float, default=5.0)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--tilt", type=float, default=1.0,
                   help="diversified-tilt strength (0=equal weight, 1=±100% of equal weight)")
    p.add_argument("--rebal", type=int, default=21,
                   help="rebalance every N trading days (default 21 ~ monthly; "
                        "1 = daily, the old turnover-heavy behaviour)")
    p.add_argument("--sp500", action="store_true",
                   help="use S&P 500 constituents (via universe.py) instead of --tickers")
    p.add_argument("--min-confidence", dest="min_confidence", type=float, default=0.0,
                   help="hold only names with score percentile >= this (0-1). "
                        "e.g. 0.90 = only the top-conviction 10%%. Higher = fewer "
                        "names, higher hit rate. 0 = off.")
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
    topk = a.topk
    if len(tickers) < 2 * topk:
        topk = max(1, len(tickers) // 2)
        print(f"Only {len(tickers)} tickers; clamping top-K to {topk}.")
    run(tickers, start, end, a.horizon, topk, a.cost_bps, a.splits, a.tilt, a.rebal,
        a.min_confidence)
