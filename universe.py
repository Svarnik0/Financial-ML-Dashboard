"""
universe.py — get a real cross-section of tickers.

sp500_tickers() scrapes the current S&P 500 constituents from Wikipedia (pandas
reads the HTML table). If that fails (offline, layout change), it falls back to a
curated, sector-diverse list of ~40 liquid large caps so the backtest still runs.

Symbols are normalised for yfinance (e.g. BRK.B -> BRK-B).
"""

from __future__ import annotations

_FALLBACK = [
    # tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "AVGO", "ORCL", "CRM", "ADBE",
    "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM", "NOW", "INTU",
    # payments / financials
    "V", "MA", "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "SPGI",
    # health
    "JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "DHR", "AMGN", "GILD",
    "ISRG", "CVS",
    # consumer
    "PG", "KO", "PEP", "WMT", "COST", "MCD", "NKE", "HD", "SBUX", "TGT", "LOW",
    "MDLZ", "CL", "DIS", "BKNG",
    # energy / industrial / utilities / comm / real estate
    "XOM", "CVX", "COP", "CAT", "BA", "GE", "HON", "UNP", "LMT", "RTX", "UPS",
    "VZ", "T", "NEE", "DUK", "SO", "AMT", "PLD",
]


def _normalize(sym: str) -> str:
    return sym.strip().upper().replace(".", "-")


def sp500_tickers() -> list[str]:
    """Current S&P 500 symbols from Wikipedia, with a curated fallback.

    Wikipedia rejects the default urllib user-agent (HTTP 403), so we fetch with
    a browser user-agent via requests, then parse the HTML.
    """
    try:
        import pandas as pd
        import requests
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                 "AppleWebKit/537.36 (KHTML, like Gecko) "
                                 "Chrome/120.0 Safari/537.36"}
        html = requests.get(url, headers=headers, timeout=30).text
        tables = pd.read_html(html)             # needs lxml installed
        syms = tables[0]["Symbol"].astype(str).map(_normalize).tolist()
        syms = [s for s in syms if s and s.isascii()]
        if len(syms) >= 100:
            return syms
        print("  (parsed too few S&P 500 symbols; using curated fallback list)")
    except Exception as e:  # noqa: BLE001
        print(f"  (S&P 500 fetch failed: {e}; using curated fallback list)")
    return [_normalize(s) for s in _FALLBACK]


if __name__ == "__main__":
    tk = sp500_tickers()
    print(f"{len(tk)} tickers; first 15: {tk[:15]}")
