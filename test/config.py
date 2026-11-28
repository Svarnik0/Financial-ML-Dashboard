"""
config.py — API keys for fetch_headlines.py, read from the environment.

NEVER hard-code keys in source. Set them before running, e.g. in the Anaconda
prompt:   set ALPHAVANTAGE_API_KEY=your_key      (or pass --key on the command line)

Finnhub (the default headline source) reads FINNHUB_API_KEY directly in
fetch_headlines.py; this file only supplies the optional Alpha Vantage key.
"""

from __future__ import annotations

import os

ALPHAVANTAGE_API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY", "")
