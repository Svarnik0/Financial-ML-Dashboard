"""
sentiment_backtest.py — does adding news sentiment actually help?

Runs walk-forward validation on the tree model TWICE — once on technical
features only, once with sentiment features added — and prints both so you can
see the difference. If sentiment carries signal, the "with sentiment" row should
show higher directional accuracy (by more than the printed margin of error) and
beat the naive baseline in more folds.

Three ways to feed it sentiment
-------------------------------
1. Self-test (offline, no data needed) — proves the plumbing works:
       py -3.10 test/sentiment_backtest.py --selftest
   Uses fake headlines deliberately correlated with tomorrow's move, so the
   sentiment row SHOULD win. A sanity check on the code, not a market claim.

2. Your own daily log (the long-run plan):
       py -3.10 test/sentiment_backtest.py --log sentiment_log.csv AAPL
   Reads the readings saved by the News tab ("Log today's reading") or by
   `news_sentiment.py AAPL --log`. Needs ~60 logged trading days (about 3
   months) before the result means anything; until then it tells you how many
   days you have.

3. A CSV of historical headlines [date, headline] (test right now):
       py -3.10 test/fetch_headlines.py AAPL 2025-12-01 2026-11-27 -o test/aapl.csv --key FINNHUB_KEY
       py -3.10 test/sentiment_backtest.py --news test/aapl.csv --finbert AAPL 2025-12-01 2026-11-27
   Finnhub's free key gives ~12 months of company headlines.

Notes
-----
* Prices are downloaded ~14 months BEFORE the test window so the indicators are
  warmed up; evaluation then covers only the window that has sentiment.
* Sentiment known by the end of day t is used to predict the t -> t+1 return:
  no look-ahead. Readings logged on non-trading days roll to the next session.
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import utils
import sentiment as S

WARMUP_DAYS = 420          # calendar days of extra price history for indicators


# --------------------------------------------------------------------------- #
# Offline synthetic data (prices + signal-carrying headlines)
# --------------------------------------------------------------------------- #
def _synthetic(signal: float = 0.6):
    n = 900
    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1.0, n)
    close = 150 + np.cumsum(noise)
    data = pd.DataFrame({
        "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1e6, 5e6, n).astype(float),
    }, index=idx)

    # Build headlines whose sentiment partly predicts the NEXT day's move.
    fwd_ret = pd.Series(close, index=idx).pct_change().shift(-1).fillna(0).values
    pos = ["earnings beat, strong guidance, analysts upgrade",
           "record revenue, bullish outlook, shares surge"]
    neg = ["earnings miss, weak guidance, analysts downgrade",
           "lawsuit, bearish outlook, shares plunge"]
    rows = []
    for d, fr in zip(idx, fwd_ret):
        lean = signal * np.sign(fr) + (1 - signal) * rng.normal()
        text = rng.choice(pos if lean >= 0 else neg)
        rows.append({"date": d, "headline": text})
    headlines = pd.DataFrame(rows)
    return data, headlines


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _naive(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(idx))
    return idx.tz_localize(None) if idx.tz is not None else idx


def _valid_dates(data: pd.DataFrame, horizon: int = 1) -> pd.DatetimeIndex:
    """The dates of the rows make_tabular keeps (same indicators + dropna)."""
    df = utils.add_indicators(data)
    df["target_ret"] = df["Close"].pct_change(horizon).shift(-horizon)
    return _naive(df.dropna().index)


def _align_to_sessions(ds: pd.DataFrame, price_index) -> pd.DataFrame:
    """Move each reading to the first trading session on/after its date
    (weekend logs -> Monday; crypto trades daily so nothing moves)."""
    sessions = _naive(price_index).normalize()
    pos = sessions.searchsorted(_naive(ds.index).normalize())
    keep = pos < len(sessions)
    out = ds[keep].copy()
    out.index = sessions[pos[keep]]
    return out[~out.index.duplicated(keep="last")]


# --------------------------------------------------------------------------- #
# Walk-forward on a given (X, y) feature set
# --------------------------------------------------------------------------- #
def _wf(X, y, n_splits, kind="xgboost"):
    from model_trees import _make_regressor
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmse, dacc, wins, n_test = [], [], 0, 0
    for tr, te in tscv.split(X):
        m = _make_regressor(kind)
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        met = utils.regression_metrics(y[te], p)
        base = float(np.sqrt(np.mean(np.square(y[te]))))
        rmse.append(met["RMSE"]); dacc.append(met["DirAcc"])
        wins += int(met["RMSE"] < base); n_test += len(te)
    return np.mean(rmse), np.mean(dacc), wins, n_test


# --------------------------------------------------------------------------- #
# Main routine
# --------------------------------------------------------------------------- #
def run(stock, start, end, news_csv=None, n_splits=5, finbert=False, use_av=False,
        log_path=None, log_model=None, log_window=None, min_days=60, selftest=False):
    backend = "finbert" if finbert else "vader"
    eval_start = None

    if (selftest or os.environ.get("__SYNTHETIC__")) and not news_csv and not log_path:
        data, headlines = _synthetic()
        ds = S.daily_sentiment(headlines, backend=backend)
        source = f"offline self-test ({backend}); headlines engineered to carry signal"

    elif log_path:
        import news_feeds as NF
        import news_sentiment as NS
        q = NF.resolve(stock, lookup_unknown=False)
        key = NS.log_key(q.kind, q.symbol, q.raw)
        raw, info = S.daily_sentiment_from_log(log_path, key, log_model, log_window)
        price_ticker = q.ticker or stock
        first, last = pd.Timestamp(info["first"]), pd.Timestamp(info["last"])
        data = utils.download_prices(price_ticker,
                                     (first - pd.Timedelta(days=WARMUP_DAYS)).date(),
                                     (last + pd.Timedelta(days=7)).date())
        ds = _align_to_sessions(raw, data.index)
        if len(ds) < min_days:
            print(f"\nNot enough history yet for {q.label}: {len(ds)} logged trading "
                  f"day(s) ({info['model']}, {info['window']}-day window, "
                  f"{first.date()} -> {last.date()}).")
            print(f"A meaningful walk-forward needs at least {min_days} (~3 months).")
            print(f"Keep logging: search {stock} in the News tab with 'Log today's "
                  f"reading' ticked, or run  py -3.10 news_sentiment.py {stock} --log  daily.")
            print("(Override with --min-days N to run anyway — results will be noise.)")
            return None
        eval_start = _naive([first])[0]
        backend = info["model"]
        source = (f"{info['model']} daily log, {info['window']}-day window, "
                  f"{len(ds)} logged trading days")
        stock = price_ticker

    else:
        if not news_csv:
            raise SystemExit("Provide --news headlines.csv, --log sentiment_log.csv, "
                             "or --selftest. See the top of this file.")
        eval_start = pd.Timestamp(start)
        data = utils.download_prices(stock,
                                     (eval_start - pd.Timedelta(days=WARMUP_DAYS)).date(), end)
        headlines = S.load_headlines_csv(news_csv)
        score_col = "av_sentiment" if use_av else None
        ds = S.daily_sentiment(headlines, backend=backend, score_col=score_col)
        source = f"{news_csv} scored with {'av_sentiment' if use_av else backend}"

    # Feature set A: technical only.  Feature set B: technical + sentiment.
    Xa, ya, _ = utils.make_tabular(data)
    Xb, yb, _, names = S.make_tabular_with_sentiment(data, ds)
    dates = _valid_dates(data)
    if eval_start is not None and len(dates) == len(ya) == len(yb):
        m = np.asarray(dates >= eval_start)
        Xa, ya, Xb, yb, dates = Xa[m], ya[m], Xb[m], yb[m], dates[m]
    covered = int(_naive(ds.index).normalize().isin(dates.normalize()).sum())

    n_splits = max(2, min(n_splits, len(ya) // 20))
    if len(ya) < 3 * n_splits:
        raise SystemExit(f"Only {len(ya)} usable days in the test window — too few.")

    rmse_a, da_a, w_a, n_test = _wf(Xa, ya, n_splits)
    rmse_b, da_b, w_b, _ = _wf(Xb, yb, n_splits)

    board = pd.DataFrame([
        {"features": "technical only", "RMSE_mean": rmse_a, "DirAcc_mean": da_a,
         f"beats_base/{n_splits}": w_a},
        {"features": "technical + sentiment", "RMSE_mean": rmse_b, "DirAcc_mean": da_b,
         f"beats_base/{n_splits}": w_b},
    ])
    pd.set_option("display.float_format", lambda v: f"{v:.5f}")
    print(f"\nSentiment backtest on {stock} — {n_splits}-fold walk-forward")
    print(f"Sentiment source: {source}")
    print(f"Test window: {dates.min().date()} -> {dates.max().date()}  "
          f"({len(ya)} trading days, {covered} with sentiment)\n")
    print(board.to_string(index=False))

    delta = da_b - da_a
    margin = 0.5 / np.sqrt(max(n_test, 1))          # 1 std. error of a ~50% hit rate
    print(f"\nDirectional-accuracy change from adding sentiment: {delta:+.3f}")
    print(f"Margin of error with {n_test} test days: about ±{margin:.3f} "
          f"(differences smaller than this are noise).")
    if abs(delta) <= margin:
        verdict = "No detectable effect — within the noise."
    elif delta > 0:
        verdict = ("Sentiment helped by more than the noise. Treat as promising, not "
                   "proven: confirm it repeats on other names and later periods.")
    else:
        verdict = "Sentiment made predictions worse by more than the noise."
    print("Reading: " + verdict)
    return board


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Does news sentiment improve predictions?")
    p.add_argument("stock", nargs="?", default="AAPL")
    p.add_argument("start", nargs="?", default="2018-01-01", help="--news mode only")
    p.add_argument("end", nargs="?", default="2024-06-01", help="--news mode only")
    p.add_argument("--selftest", action="store_true", help="offline plumbing check")
    p.add_argument("--log", dest="log_path", default=None,
                   help="sentiment_log.csv built by the News tab / news_sentiment.py --log")
    p.add_argument("--log-model", default=None, help="FinBERT or VADER (default: FinBERT if logged)")
    p.add_argument("--log-window", type=int, default=None, help="search window to use (default: most common)")
    p.add_argument("--min-days", type=int, default=60, help="minimum logged trading days")
    p.add_argument("--news", default=None, help="CSV of [date, headline]")
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--finbert", action="store_true", help="score --news headlines with FinBERT")
    p.add_argument("--av-sentiment", dest="use_av", action="store_true",
                   help="use the av_sentiment column from the CSV instead of re-scoring")
    a = p.parse_args()
    run(a.stock, a.start, a.end, a.news, a.splits, a.finbert, a.use_av,
        a.log_path, a.log_model, a.log_window, a.min_days, a.selftest)
