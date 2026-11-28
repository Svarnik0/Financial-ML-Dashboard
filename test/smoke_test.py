"""
smoke_test.py — offline check that the dashboard's building blocks still work.

No network, no model downloads, no GPU: fake prices and fake news feeds are
injected, then each core module is exercised once and checked for sane, finite
output. Run it after editing any app file (from the project folder):

    py -3.10 test/smoke_test.py

Each check prints PASS or FAIL (with the reason); the exit code is non-zero if
anything failed. For the real CNN-LSTM forecast on live data use
test/debug_forecast.py instead.
"""

import os
import sys
import tempfile
import time
import traceback
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import numpy as np
import pandas as pd

import utils


# --------------------------------------------------------------------------- #
# Fake data (deterministic per symbol)
# --------------------------------------------------------------------------- #
END = pd.Timestamp.today().normalize()


def fake_prices(symbol, start=None, end=None, **_):
    n = 1300
    idx = pd.bdate_range(end=END, periods=n)
    rng = np.random.default_rng(zlib.crc32(str(symbol).encode()))
    drift = rng.normal(0.0003, 0.0004)
    close = 50 * np.exp(np.cumsum(rng.normal(drift, rng.uniform(0.01, 0.025), n)))
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Adj Close": close,
                         "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float)},
                        index=idx)


utils.download_prices = fake_prices          # every module calls utils.download_prices


def _rss(items):
    from email.utils import format_datetime
    from datetime import timezone
    now = pd.Timestamp.now(tz=timezone.utc).to_pydatetime()
    body = "".join(
        f"<item><title>{t}</title><link>https://example.com/{zlib.crc32(t.encode())}</link>"
        f"<pubDate>{format_datetime(now - pd.Timedelta(hours=h).to_pytimedelta())}</pubDate>"
        f"<description>{s}</description></item>"
        for i, (t, h, s) in enumerate(items))
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>{body}</channel></rss>'.encode()


FAKE_FEEDS = {
    "search": _rss([("Apple shares jump after iPhone sales beat estimates", 2, ""),
                    ("Apple faces EU fine over App Store rules", 30, "")]),
    "general": _rss([("Apple supplier expands India plant", 6, "Production shift continues."),
                     ("Pineapple prices soar", 4, "Fruit markets."),
                     ("Fed holds rates steady", 5, "Powell signals patience.")]),
}


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


@check("utils: indicators are finite")
def _():
    df = utils.add_indicators(fake_prices("AAPL")).dropna(subset=utils.FEATURE_COLUMNS)
    assert len(df) > 1000, f"only {len(df)} rows"
    assert np.isfinite(df[utils.FEATURE_COLUMNS].to_numpy()).all(), "non-finite feature"


@check("model_hybrid: split adjustment + 21-day forward path")
def _():
    import model_hybrid as MH
    data = fake_prices("AAPL")
    raw = data.copy()
    for c in ["Open", "High", "Low", "Close"]:
        raw.iloc[900:, raw.columns.get_loc(c)] /= 4.0          # unadjusted 4:1 split
    adj = MH._adjust_ohlc(raw)
    assert adj["Close"].pct_change().min() > -0.5, "split jump not removed"

    class Steady:
        def predict(self, x, verbose=0):
            return np.array([[0.001]])

    fc, recent, method = MH._forecast_forward(adj, Steady(), 21)
    assert method == "model" and len(fc) == 21, (method, len(fc))
    assert np.isfinite(fc.to_numpy()).all() and fc.index[0] > data.index[-1]


@check("model_hybrid: a NaN model falls back to the drift projection")
def _():
    import model_hybrid as MH

    class Broken:
        def predict(self, x, verbose=0):
            return np.array([[np.nan]])

    fc, _, method = MH._forecast_forward(fake_prices("AAPL"), Broken(), 10)
    assert method == "drift" and len(fc) == 10 and np.isfinite(fc.to_numpy()).all()


@check("vol_model: forward volatility curve")
def _():
    import vol_model as VM
    curve, _ = VM.forecast_vol_curve("AAPL", "2020-01-01", str(END.date()), use_vix=False)
    assert not curve.empty, "empty curve"
    v = curve["Forecast"].to_numpy()
    assert np.isfinite(v).all() and (v > 0).all(), v


@check("verdict: stance + volatility-targeted size (stock and crypto)")
def _():
    import verdict as V
    for t in ("AAPL", "BTC-USD"):
        v = V.build_verdict(t, "2021-01-01", str(END.date()), exp_vol=20.0, account=10_000)
        assert v.stance in ("Overweight", "Neutral", "Avoid"), v.stance
        assert 0.0 <= v.weight <= 1.0 and v.reasons, (t, v.weight)


@check("advisor_backtest: replay vs buy-and-hold")
def _():
    import advisor_backtest as AB
    uni = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO", "CAT", "BA", "PG", "WMT", "GE", "HON"]
    res = AB.run(uni, "2021-01-01", str(END.date()), topk=6)
    eq = res["equity"]
    assert eq.shape[1] == 3 and not eq.isna().any().any(), "bad equity curves"
    assert np.isfinite(res["stats"]["Sharpe"].to_numpy()).all(), "non-finite Sharpe"


@check("direction_backtest: momentum strategy for the dashboard")
def _():
    import direction_backtest as D
    uni = ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "KO", "CAT", "BA", "PG", "WMT"]
    board, equity, picks, imp = D.backtest_for_ui(uni, "2022-01-01", str(END.date()),
                                                  topk=3, cost_bps=10)
    assert len(board) > 0 and len(equity) > 0, "empty results"


@check("news_feeds: resolve keywords + search with fake feeds")
def _():
    import news_feeds as NF
    cases = {"AAPL": "equity", "apple": "equity", "bitcoin": "crypto",
             "ETH-USDT": "crypto", "interest rates": "keyword"}
    for text, kind in cases.items():
        got = NF.resolve(text, lookup_unknown=False).kind
        assert got == kind, f"{text!r} -> {got}"
    NF._get = lambda url, ua, timeout: (
        FAKE_FEEDS["search"] if ("google" in url or "yahoo" in url)
        else FAKE_FEEDS["general"] if "cnbc" in url else _rss([]))
    q, df, status = NF.search("AAPL", days=7)
    titles = list(df["title"])
    assert "Apple supplier expands India plant" in titles, "relevant item missing"
    assert "Pineapple prices soar" not in titles and "Fed holds rates steady" not in titles
    assert titles.count("Apple shares jump after iPhone sales beat estimates") == 1, "dedup failed"


@check("news_sentiment: VADER scoring, aggregate, daily log")
def _():
    import news_feeds as NF
    import news_sentiment as NS
    q, df, _ = NF.search("AAPL", days=7)               # fake feeds from the check above
    scored = NS.score_articles(df, NS.get_scorer("vader"))
    agg = NS.aggregate(scored, 7)
    assert agg["n"] > 0 and -1 <= agg["score"] <= 1, agg
    path = os.path.join(tempfile.mkdtemp(), "log.csv")
    for _ in range(2):                                  # same day twice -> one row
        NS.log_snapshot("AAPL", q.label, q.kind, 7, "VADER", agg, path=path)
    assert len(NS.load_history("AAPL", path=path)) == 1, "log upsert failed"


# --------------------------------------------------------------------------- #
def main():
    print(f"Offline smoke test — {len(CHECKS)} checks\n")
    failed = 0
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            fn()
            print(f"  PASS  {name}  ({time.time() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}\n        {type(exc).__name__}: {exc}")
            if os.environ.get("SMOKE_VERBOSE"):
                traceback.print_exc()
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
