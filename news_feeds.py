"""
news_feeds.py — keyword news aggregator for the dashboard's News tab.

Type a stock ticker (AAPL), a company name (Tesla), a crypto (BTC, bitcoin,
ETH-USD) or a free topic ("interest rates") and this pulls matching items from
several free RSS/Atom sources in parallel — no API keys needed:

  Google News     keyword search (two queries for tickers: name/symbol + "stock")
  Ticker feeds    Yahoo Finance headlines (stocks & crypto), Seeking Alpha (stocks)
  Market press    CNBC, MarketWatch, Investing.com, Benzinga  -> filtered by keyword
  Crypto press    CoinDesk, Cointelegraph, Decrypt, Bitcoin Magazine, CryptoSlate
                  -> filtered by keyword
  SEC filings     EDGAR filings feed for the ticker (US stocks only)
  Reddit          search feed (optional; social, noisier)

"General" feeds (market/crypto press) publish everything, so they are filtered to
items whose headline or summary mentions the company/coin. Results are
de-duplicated across sources, restricted to the chosen time window and sorted
newest first. Every feed's outcome (ok / failed / skipped, items kept) is
reported, because public feeds go down or block requests from time to time.

Terminal test:
    py -3.10 news_feeds.py AAPL
    py -3.10 news_feeds.py bitcoin --days 3
    py -3.10 news_feeds.py "interest rates" --groups "Google News" "Market press"

SEC asks automated clients to identify themselves; set SEC_USER_AGENT to
something like "Your Name your@email.com" if the SEC feed is refused.
"""

from __future__ import annotations

import argparse
import html
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from urllib.parse import quote_plus

import pandas as pd

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
SEC_UA = os.environ.get("SEC_USER_AGENT", "QuantDashboard research admin@example.com")

GROUPS = ["Google News", "Ticker feeds", "Market press", "Crypto press",
          "SEC filings", "Reddit"]
DEFAULT_GROUPS = ["Google News", "Ticker feeds", "Market press", "Crypto press",
                  "SEC filings"]

MARKET_FEEDS = [
    ("CNBC Top News", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("CNBC Finance", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
    ("CNBC Earnings", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839135"),
    ("MarketWatch Top Stories", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("MarketWatch Market Pulse", "https://feeds.content.dowjones.io/public/rss/mw_marketpulse"),
    ("Investing.com Stock News", "https://www.investing.com/rss/news_25.rss"),
    ("Benzinga", "https://www.benzinga.com/feed"),
]
CRYPTO_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("Bitcoin Magazine", "https://bitcoinmagazine.com/.rss/full/"),
    ("CryptoSlate", "https://cryptoslate.com/feed/"),
]
# Equities whose news regularly shows up in the crypto press.
CRYPTO_RELATED_EQUITIES = {"COIN", "MSTR", "HOOD", "MARA", "RIOT", "CLSK", "XYZ",
                           "SQ", "PYPL", "IBIT", "GBTC"}

# Names used to (a) build searches and (b) match headlines in general feeds.
# Matching is case-SENSITIVE for these, so "Meta" won't match "meta-analysis".
EQUITY_NAMES = {
    "AAPL": ["Apple"], "MSFT": ["Microsoft"], "GOOGL": ["Alphabet", "Google"],
    "GOOG": ["Alphabet", "Google"], "AMZN": ["Amazon"], "NVDA": ["Nvidia", "NVIDIA"],
    "META": ["Meta Platforms", "Meta", "Facebook"], "AVGO": ["Broadcom"],
    "ORCL": ["Oracle"], "CRM": ["Salesforce"], "ADBE": ["Adobe"],
    "JPM": ["JPMorgan", "JP Morgan"], "BAC": ["Bank of America"],
    "WFC": ["Wells Fargo"], "GS": ["Goldman Sachs"], "MS": ["Morgan Stanley"],
    "JNJ": ["Johnson & Johnson"], "UNH": ["UnitedHealth"], "PFE": ["Pfizer"],
    "MRK": ["Merck"], "ABBV": ["AbbVie"], "LLY": ["Eli Lilly", "Lilly"],
    "PG": ["Procter & Gamble"], "KO": ["Coca-Cola"], "PEP": ["PepsiCo", "Pepsi"],
    "WMT": ["Walmart"], "COST": ["Costco"], "MCD": ["McDonald's", "McDonald’s"],
    "NKE": ["Nike"], "HD": ["Home Depot"], "XOM": ["Exxon Mobil", "ExxonMobil", "Exxon"],
    "CVX": ["Chevron"], "CAT": ["Caterpillar"], "BA": ["Boeing"],
    "GE": ["GE Aerospace", "General Electric"], "HON": ["Honeywell"],
    "VZ": ["Verizon"], "T": ["AT&T"], "NEE": ["NextEra Energy", "NextEra"],
    "DUK": ["Duke Energy"], "SO": ["Southern Company"], "TSLA": ["Tesla"],
    "NFLX": ["Netflix"], "AMD": ["AMD", "Advanced Micro Devices"], "INTC": ["Intel"],
    "COIN": ["Coinbase"], "MSTR": ["MicroStrategy", "Strategy Inc"],
    "PLTR": ["Palantir"], "UBER": ["Uber"], "DIS": ["Disney"], "HOOD": ["Robinhood"],
    "SPY": ["S&P 500"], "QQQ": ["Nasdaq 100", "Nasdaq-100"],
}
CRYPTO_NAMES = {
    "BTC": ["Bitcoin"], "ETH": ["Ethereum", "Ether"], "BNB": ["BNB", "Binance Coin"],
    "SOL": ["Solana"], "XRP": ["XRP", "Ripple"], "ADA": ["Cardano"],
    "DOGE": ["Dogecoin"], "AVAX": ["Avalanche"], "DOT": ["Polkadot"],
    "LINK": ["Chainlink"], "MATIC": ["Polygon"], "POL": ["Polygon"],
    "LTC": ["Litecoin"], "TRX": ["Tron", "TRON"], "BCH": ["Bitcoin Cash"],
    "XLM": ["Stellar"], "ATOM": ["Cosmos"], "UNI": ["Uniswap"],
    "ETC": ["Ethereum Classic"], "FIL": ["Filecoin"], "APT": ["Aptos"],
    "ARB": ["Arbitrum"], "OP": ["Optimism"], "NEAR": ["NEAR Protocol"],
    "ICP": ["Internet Computer"], "HBAR": ["Hedera"], "VET": ["VeChain"],
    "ALGO": ["Algorand"], "AAVE": ["Aave"], "MKR": ["Maker", "MakerDAO"],
    "INJ": ["Injective"], "RNDR": ["Render"], "XMR": ["Monero"], "XTZ": ["Tezos"],
}
_CRYPTO_QUOTES = ("-USD", "-USDT", "-USDC", "-EUR", "-GBP")


# --------------------------------------------------------------------------- #
# Resolve what the user typed
# --------------------------------------------------------------------------- #
@dataclass
class Query:
    raw: str
    kind: str                       # "equity" | "crypto" | "keyword"
    ticker: str | None = None       # Yahoo form: AAPL, BTC-USD
    symbol: str | None = None       # bare symbol: AAPL, BTC
    names: list = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.kind == "keyword":
            return self.raw
        name = self.names[0] if self.names else self.symbol
        return f"{name} ({self.symbol})" if name and name != self.symbol else str(self.symbol)

    def patterns(self) -> list:
        """Regexes used to decide whether a general-feed item is relevant."""
        pats = []
        if self.kind == "keyword":
            for w in [self.raw]:
                pats.append(re.compile(_bounded(re.escape(w)), re.IGNORECASE))
            return pats
        for n in self.names:
            pats.append(re.compile(_bounded(re.escape(n))))
        if self.symbol and len(self.symbol) >= 2:
            pats.append(re.compile(_bounded(re.escape(self.symbol))))   # case-sensitive
        if self.symbol:
            pats.append(re.compile(r"\$" + re.escape(self.symbol) + r"(?![A-Za-z0-9])"))
        return pats


def _bounded(p: str) -> str:
    return r"(?<![A-Za-z0-9])" + p + r"(?![A-Za-z0-9])"


@lru_cache(maxsize=256)
def _lookup_name(ticker: str) -> str | None:
    """Best-effort company name for an unknown ticker via yfinance (cached)."""
    try:
        from concurrent.futures import ThreadPoolExecutor as _TPE
        import yfinance as yf

        def _info():
            info = yf.Ticker(ticker).get_info() or {}
            return info.get("shortName") or info.get("longName")

        with _TPE(max_workers=1) as ex:
            name = ex.submit(_info).result(timeout=6)
        if not name:
            return None
        name = re.sub(r",?\s+(Inc\.?|Incorporated|Corporation|Corp\.?|Company|Co\.?|"
                      r"Holdings?|plc|PLC|Ltd\.?|Limited|N\.V\.|S\.A\.|AG|SE)$", "",
                      name.strip()).strip(" ,")
        return name or None
    except Exception:
        return None


def resolve(text: str, lookup_unknown: bool = True) -> Query:
    raw = (text or "").strip()
    up = raw.upper()

    # Crypto pair such as BTC-USD / ETH-USDT
    if any(up.endswith(q) for q in _CRYPTO_QUOTES):
        base = up.split("-")[0]
        return Query(raw, "crypto", ticker=f"{base}-USD", symbol=base,
                     names=CRYPTO_NAMES.get(base, [base]))
    # Known crypto symbol or name (BTC, bitcoin)
    if up in CRYPTO_NAMES:
        return Query(raw, "crypto", ticker=f"{up}-USD", symbol=up, names=CRYPTO_NAMES[up])
    for sym, names in CRYPTO_NAMES.items():
        if raw.lower() in [n.lower() for n in names]:
            return Query(raw, "crypto", ticker=f"{sym}-USD", symbol=sym, names=names)
    # Known equity ticker or company name (AAPL, apple, Tesla)
    if up in EQUITY_NAMES:
        return Query(raw, "equity", ticker=up, symbol=up, names=EQUITY_NAMES[up])
    for sym, names in EQUITY_NAMES.items():
        if raw.lower() in [n.lower() for n in names]:
            return Query(raw, "equity", ticker=sym, symbol=sym, names=names)
    # Unknown, but typed like a ticker (uppercase, 1-5 letters, optional .X)
    if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z]{1,2})?", raw):
        name = _lookup_name(raw) if lookup_unknown else None
        return Query(raw, "equity", ticker=raw, symbol=raw, names=[name] if name else [])
    # Anything else is a free topic
    return Query(raw, "keyword")


# --------------------------------------------------------------------------- #
# Which feeds to read for a query
# --------------------------------------------------------------------------- #
@dataclass
class Feed:
    group: str
    label: str
    url: str | None
    filter: bool            # True -> keep only items mentioning the query
    ua: str = BROWSER_UA
    skip_reason: str | None = None


def _google(q: str, days: int) -> str:
    return ("https://news.google.com/rss/search?q=" + quote_plus(f"{q} when:{days}d")
            + "&hl=en-US&gl=US&ceid=US:en")


def build_feeds(q: Query, groups, days: int) -> list[Feed]:
    groups = set(groups or DEFAULT_GROUPS)
    feeds: list[Feed] = []
    primary = q.names[0] if q.names else None

    if "Google News" in groups:
        if q.kind == "keyword":
            feeds.append(Feed("Google News", "Google News", _google(q.raw, days), False))
        else:
            terms = [f'"{n}"' for n in q.names[:2]] + ([q.symbol] if q.symbol else [])
            feeds.append(Feed("Google News", "Google News",
                              _google("(" + " OR ".join(terms) + ")", days), False))
            ctx = "stock" if q.kind == "equity" else "crypto"
            feeds.append(Feed("Google News", f"Google News · {ctx}",
                              _google(f"{q.symbol} {ctx}", days), False))

    if "Ticker feeds" in groups:
        if q.ticker:
            feeds.append(Feed("Ticker feeds", "Yahoo Finance",
                              "https://feeds.finance.yahoo.com/rss/2.0/headline?s="
                              + quote_plus(q.ticker) + "&region=US&lang=en-US", False))
        else:
            feeds.append(Feed("Ticker feeds", "Yahoo Finance", None, False,
                              skip_reason="needs a ticker"))
        if q.kind == "equity":
            feeds.append(Feed("Ticker feeds", "Seeking Alpha",
                              f"https://seekingalpha.com/api/sa/combined/{q.symbol}.xml", False))

    if "Market press" in groups:
        for label, url in MARKET_FEEDS:
            feeds.append(Feed("Market press", label, url, True))

    if "Crypto press" in groups:
        relevant = (q.kind in ("crypto", "keyword")
                    or (q.symbol or "") in CRYPTO_RELATED_EQUITIES)
        for label, url in CRYPTO_FEEDS:
            feeds.append(Feed("Crypto press", label, url if relevant else None, True,
                              skip_reason=None if relevant else "not a crypto query"))

    if "SEC filings" in groups:
        if q.kind == "equity":
            feeds.append(Feed("SEC filings", "SEC EDGAR",
                              "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                              f"&CIK={q.symbol}&type=&dateb=&owner=include&count=40&output=atom",
                              False, ua=SEC_UA))
        else:
            feeds.append(Feed("SEC filings", "SEC EDGAR", None, False,
                              skip_reason="US stocks only"))

    if "Reddit" in groups:
        t = "day" if days <= 1 else "week" if days <= 7 else "month"
        rq = q.raw if q.kind == "keyword" else (primary or q.symbol)
        if q.kind != "keyword" and q.symbol and primary:
            rq = f'"{primary}" OR {q.symbol}'
        feeds.append(Feed("Reddit", "Reddit search",
                          f"https://www.reddit.com/search.rss?q={quote_plus(rq)}&sort=new&t={t}",
                          False))
    return feeds


# --------------------------------------------------------------------------- #
# Fetch + parse
# --------------------------------------------------------------------------- #
def _get(url: str, ua: str, timeout: float) -> bytes:
    import requests
    r = requests.get(url, timeout=timeout, headers={
        "User-Agent": ua,
        "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.8",
    })
    r.raise_for_status()
    return r.content


_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _clean(s: str) -> str:
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", s or ""))).strip()


def _when(e) -> datetime | None:
    ts = e.get("published_parsed") or e.get("updated_parsed")
    if not ts:
        return None
    try:
        return datetime(*ts[:6], tzinfo=timezone.utc)
    except Exception:
        return None


def _parse(content: bytes, feed: Feed) -> list[dict]:
    import feedparser
    fp = feedparser.parse(content)
    if not fp.entries and getattr(fp, "bozo", False):
        raise ValueError("not a readable RSS/Atom feed")
    rows = []
    for e in fp.entries:
        title = _clean(e.get("title", ""))
        link = e.get("link", "") or ""
        if not title or not re.match(r"https?://", link):
            continue
        summary = _clean(e.get("summary", "") or e.get("description", ""))
        publisher = feed.label
        src = e.get("source")
        if src and src.get("title"):                       # Google News: real outlet
            publisher = src.get("title")
            suffix = " - " + publisher
            if title.endswith(suffix):
                title = title[: -len(suffix)].strip()
        if feed.group == "Reddit":
            tags = e.get("tags") or []
            if tags and tags[0].get("label"):
                publisher = tags[0].get("label")
        if feed.group == "SEC filings":
            publisher = "SEC EDGAR"
        # Google's "summary" is just the headline + outlet link again; drop it.
        if summary and title and summary.lower().startswith(title.lower()[:40]):
            summary = ""
        rows.append({
            "published": _when(e), "title": title, "link": link,
            "publisher": publisher, "group": feed.group, "feed": feed.label,
            "summary": summary[:400],
        })
    return rows


def search(text: str, groups=None, days: int = 7, limit: int = 60,
           timeout: float = 8.0, max_workers: int = 12):
    """Run a news search. Returns (query, articles_df, status_df)."""
    q = resolve(text)
    feeds = build_feeds(q, groups, days)
    pats = q.patterns()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    def work(feed: Feed):
        st = {"group": feed.group, "feed": feed.label, "status": "ok",
              "fetched": 0, "kept": 0, "detail": ""}
        if feed.url is None:
            st.update(status="skipped", detail=feed.skip_reason or "")
            return st, []
        try:
            rows = _parse(_get(feed.url, feed.ua, timeout), feed)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).split("\n")[0][:120]
            st.update(status="failed", detail=f"{type(exc).__name__}: {msg}")
            return st, []
        st["fetched"] = len(rows)
        kept = []
        for r in rows:
            if r["published"] is not None and r["published"] < cutoff:
                continue
            blob = r["title"] + " " + r["summary"]
            if feed.filter and not any(p.search(blob) for p in pats):
                continue
            r["in_title"] = any(p.search(r["title"]) for p in pats)
            kept.append(r)
        st["kept"] = len(kept)
        return st, kept

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(work, feeds))

    status = pd.DataFrame([s for s, _ in results])
    rows = [r for _, rs in results for r in rs]
    cols = ["published", "title", "link", "publisher", "group", "feed", "summary", "in_title"]
    if not rows:
        return q, pd.DataFrame(columns=cols), status

    df = pd.DataFrame(rows)
    # De-duplicate the same story syndicated across feeds (keep the richest copy).
    df["_key"] = (df["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True)
                  .str.strip().str[:90])
    df["_has_sum"] = df["summary"].str.len() > 0
    df = (df.sort_values(["_has_sum"], ascending=False)
            .drop_duplicates("_key").drop_duplicates("link"))
    df["published"] = pd.to_datetime(df["published"], utc=True)
    df = (df.sort_values("published", ascending=False, na_position="last")
            .head(limit).reset_index(drop=True))
    return q, df[cols], status


def news_flow(df: pd.DataFrame) -> pd.Series:
    """Articles per day — a simple 'how much is this being talked about' gauge."""
    d = df.dropna(subset=["published"])
    if d.empty:
        return pd.Series(dtype=int)
    return d.groupby(d["published"].dt.tz_convert(None).dt.normalize()).size().rename("Articles")


# --------------------------------------------------------------------------- #
# Terminal use
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Search news feeds for a ticker, crypto or topic.")
    ap.add_argument("query")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--groups", nargs="*", default=None, help=f"subset of {GROUPS}")
    a = ap.parse_args()
    q, df, status = search(a.query, a.groups, a.days, a.limit)
    print(f"\nQuery: {q.label}   [{q.kind}]   last {a.days} day(s)\n")
    print(status.to_string(index=False))
    print(f"\n{len(df)} article(s):\n")
    for _, r in df.iterrows():
        when = r["published"].strftime("%Y-%m-%d %H:%M") if pd.notna(r["published"]) else "undated"
        print(f"- [{when}] {r['title']}  ({r['publisher']} · {r['group']})")


if __name__ == "__main__":
    main()
