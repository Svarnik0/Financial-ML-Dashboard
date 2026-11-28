"""
fetch_headlines.py — download REAL dated headlines for a ticker into a CSV that
sentiment_backtest.py can consume.

Sources
-------
* finnhub  (DEFAULT, free): company-news endpoint. Free key at
  https://finnhub.io/register . Free tier covers roughly the last ~12 months of
  company news, rate-limited ~60 calls/min. No sentiment score, so score the
  headlines with VADER/FinBERT in the backtest (do NOT pass --av-sentiment).
* alphavantage (PREMIUM): NEWS_SENTIMENT. As of now this is a *premium* endpoint
  — the free key returns a "premium endpoint" message. Kept for anyone who has a
  paid plan; it also supplies a finance-aware sentiment score (av_sentiment).

Usage
-----
    py -3.10 test/fetch_headlines.py AAPL 2023-06-01 2024-06-01 -o headlines.csv --key FINNHUBKEY
    py -3.10 test/fetch_headlines.py AAPL 2023-06-01 2024-06-01 --source alphavantage --key AVKEY

Key resolution if --key is omitted:
    finnhub       -> FINNHUB_API_KEY (env)
    alphavantage  -> config.ALPHAVANTAGE_API_KEY / ALPHAVANTAGE_API_KEY (env)

Output CSV columns: date, headline, av_sentiment   (av_sentiment blank for finnhub)
Then:
    py -3.10 test/sentiment_backtest.py --news headlines.csv AAPL 2023-06-01 2024-06-01
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd


# --------------------------------------------------------------------------- #
# Finnhub (default, free)
# --------------------------------------------------------------------------- #
FINNHUB_URL = "https://finnhub.io/api/v1/company-news"


def _parse_finnhub(payload, ticker) -> list[dict]:
    if isinstance(payload, dict):  # errors come back as a dict
        msg = payload.get("error") or str(payload)[:200]
        raise RuntimeError(f"Finnhub: {msg}")
    rows = []
    for art in payload:  # payload is a list
        headline = (art.get("headline") or "").strip()
        ts = art.get("datetime")
        if not headline or not ts:
            continue
        date = pd.to_datetime(int(ts), unit="s").strftime("%Y-%m-%d")
        rows.append({"date": date, "headline": headline, "av_sentiment": ""})
    return rows


def fetch_finnhub(ticker, start, end, api_key, pause=1.1) -> pd.DataFrame:
    import requests
    all_rows, seen = [], set()
    for tf, tt in _month_windows(start, end):
        params = {"symbol": ticker, "from": tf, "to": tt, "token": api_key}
        try:
            resp = requests.get(FINNHUB_URL, params=params, timeout=30)
            if resp.status_code == 403:
                print(f"  {tf}: 403 (free tier can't reach this date range)", file=sys.stderr)
                continue
            rows = _parse_finnhub(resp.json(), ticker)
        except RuntimeError as e:
            print(f"  stopped at {tf}: {e}", file=sys.stderr); break
        except Exception as e:  # noqa: BLE001
            print(f"  network error at {tf}: {e}", file=sys.stderr); break
        for r in rows:
            key = (r["date"], r["headline"])
            if key not in seen:
                seen.add(key); all_rows.append(r)
        print(f"  {tf}: +{len(rows)} (total {len(all_rows)})", file=sys.stderr)
        time.sleep(pause)  # respect the ~60/min free limit
    return pd.DataFrame(all_rows, columns=["date", "headline", "av_sentiment"])


# --------------------------------------------------------------------------- #
# Alpha Vantage (premium)
# --------------------------------------------------------------------------- #
AV_URL = "https://www.alphavantage.co/query"


def _parse_av(payload: dict, ticker: str) -> list[dict]:
    if not isinstance(payload, dict):
        raise RuntimeError("Unexpected response (not JSON object).")
    if "feed" not in payload:
        msg = (payload.get("Information") or payload.get("Note")
               or payload.get("Error Message") or str(payload)[:200])
        raise RuntimeError(f"Alpha Vantage: {msg}")
    rows = []
    for art in payload["feed"]:
        title = (art.get("title") or "").strip()
        tp = art.get("time_published", "")
        if not title or len(tp) < 8:
            continue
        date = f"{tp[0:4]}-{tp[4:6]}-{tp[6:8]}"
        av_sent = art.get("overall_sentiment_score")
        for ts in art.get("ticker_sentiment", []):
            if ts.get("ticker", "").upper() == ticker.upper():
                av_sent = ts.get("ticker_sentiment_score", av_sent); break
        try:
            av_sent = float(av_sent)
        except (TypeError, ValueError):
            av_sent = ""
        rows.append({"date": date, "headline": title, "av_sentiment": av_sent})
    return rows


def fetch_alpha_vantage(ticker, start, end, api_key, pause=1.0) -> pd.DataFrame:
    import requests
    all_rows, seen = [], set()
    for tf, tt in _month_windows(start, end):
        params = {"function": "NEWS_SENTIMENT", "tickers": ticker,
                  "time_from": tf.replace("-", "") + "T0000",
                  "time_to": tt.replace("-", "") + "T0000",
                  "limit": 1000, "apikey": api_key}
        try:
            rows = _parse_av(requests.get(AV_URL, params=params, timeout=30).json(), ticker)
        except RuntimeError as e:
            print(f"  stopped at {tf}: {e}", file=sys.stderr); break
        except Exception as e:  # noqa: BLE001
            print(f"  network error at {tf}: {e}", file=sys.stderr); break
        for r in rows:
            key = (r["date"], r["headline"])
            if key not in seen:
                seen.add(key); all_rows.append(r)
        print(f"  {tf}: +{len(rows)} (total {len(all_rows)})", file=sys.stderr)
        time.sleep(pause)
    return pd.DataFrame(all_rows, columns=["date", "headline", "av_sentiment"])


# --------------------------------------------------------------------------- #
# Shared
# --------------------------------------------------------------------------- #
def _month_windows(start: str, end: str):
    """Yield (from, to) as 'YYYY-MM-DD', month by month."""
    cur = pd.Timestamp(start).normalize()
    stop = pd.Timestamp(end).normalize()
    while cur < stop:
        nxt = min(cur + pd.offsets.MonthBegin(1), stop)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt


def _resolve_key(source, cli_key):
    if cli_key:
        return cli_key
    if source == "finnhub":
        return os.environ.get("FINNHUB_API_KEY", "")
    try:
        import config
        return config.ALPHAVANTAGE_API_KEY
    except Exception:
        return os.environ.get("ALPHAVANTAGE_API_KEY", "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("-o", "--out", default="headlines.csv")
    p.add_argument("--source", choices=["finnhub", "alphavantage"], default="finnhub")
    p.add_argument("--key", default=None)
    a = p.parse_args()

    key = _resolve_key(a.source, a.key)
    if not key:
        env = "FINNHUB_API_KEY" if a.source == "finnhub" else "ALPHAVANTAGE_API_KEY"
        sys.exit(f"No {a.source} key. Pass --key or set {env}. "
                 f"Free Finnhub key: https://finnhub.io/register")

    print(f"Fetching {a.ticker} {a.start} -> {a.end} from {a.source} …", file=sys.stderr)
    fetch = fetch_finnhub if a.source == "finnhub" else fetch_alpha_vantage
    df = fetch(a.ticker, a.start, a.end, key)
    if df.empty:
        sys.exit("No headlines returned (check key, date range, or daily limit). "
                 "Finnhub free tier only covers ~the last 12 months.")
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} headlines to {a.out}")


if __name__ == "__main__":
    main()
