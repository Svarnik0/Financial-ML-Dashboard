"""
sentiment.py — turn news headlines into a daily sentiment feature, and test
whether it actually improves the models.

Why
---
Technical indicators only re-describe past prices, so models built on them hug
the naive baseline (you saw this in the walk-forward run). Sentiment brings in
*new* information — what the market is reading — which the price history doesn't
contain. The research is encouraging but mixed: FinBERT-LSTM style models report
gains, yet large-scale studies warn the edge is often not consistently
exploitable once you account for market efficiency. So this module doesn't
assume sentiment helps — it *measures* whether it does, via walk-forward.

Scorer
------
Default is VADER (pure-python, offline, no API key). It's a general-purpose
lexicon; a finance-tuned model like FinBERT is more accurate on earnings/ratings
language and is supported here if `transformers` + a FinBERT checkpoint are
installed (see `score_texts(..., backend="finbert")`).

Data
----
The honest constraint: a proper backtest needs HISTORICAL headlines aligned to
each trading day, but free news feeds only reach back a few weeks. So this
module reads either a CSV of dated headlines ([date, headline], e.g. from
fetch_headlines.py) or the daily readings the dashboard saves to
sentiment_log.csv. Scoring itself lives in news_sentiment.py, shared with the
dashboard's News tab.
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import utils


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def score_texts(texts, backend: str = "vader") -> np.ndarray:
    """Return a sentiment score in [-1, 1] per text.

    Uses the same scorers as the dashboard's News tab (news_sentiment.py):
      vader   -> VADER compound score
      finbert -> P(positive) - P(negative) from ProsusAI/finbert, loaded once and
                 cached; falls back to VADER (with a printed reason) if it can't load.
    """
    import news_sentiment as NS
    texts = ["" if t is None else str(t) for t in texts]
    scorer = NS.get_scorer(backend)
    if backend == "finbert" and scorer.name != "FinBERT":
        print("[sentiment] " + scorer.note + " — using VADER instead.")
    return scorer.score(texts)["score"].to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# Daily aggregation
# --------------------------------------------------------------------------- #
def daily_sentiment(headlines: pd.DataFrame, backend: str = "vader",
                    score_col: str | None = None) -> pd.DataFrame:
    """headlines: DataFrame with columns ['date', 'headline'].

    Returns a DAILY frame indexed by date with:
      sent_mean  — average headline sentiment that day
      sent_count — how many headlines (confidence proxy)
      sent_std   — disagreement among headlines

    If `score_col` is given and present (e.g. 'av_sentiment' from
    fetch_headlines.py), those precomputed, finance-aware scores are used
    directly instead of re-scoring the text with `backend`. This is usually
    better than VADER, which misreads finance vocabulary ("beats estimates",
    "shares slip") — see the README note.
    """
    df = headlines.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if score_col and score_col in df.columns:
        df["score"] = pd.to_numeric(df[score_col], errors="coerce")
        df = df.dropna(subset=["score"])
    else:
        df["score"] = score_texts(df["headline"].tolist(), backend=backend)
    g = df.groupby("date")["score"]
    out = pd.DataFrame({
        "sent_mean": g.mean(),
        "sent_count": g.count(),
        "sent_std": g.std().fillna(0.0),
    })
    return out


def daily_sentiment_from_log(path: str, key: str, model: str | None = None,
                             window: int | None = None):
    """Daily sentiment features from sentiment_log.csv — the history built by the
    dashboard's News tab ("Log today's reading") or `news_sentiment.py --log`.

    Each logged day becomes:
      sent_mean  — the recency/mention-weighted score that day
      sent_count — number of articles scored
      sent_std   — disagreement: std of a +1/0/-1 label given the pos/neg shares

    Picks FinBERT rows if present (else the most common model) and the most
    common search window, unless told otherwise. Returns (frame, info).
    """
    log = pd.read_csv(path)
    log = log[log["key"].astype(str) == str(key)]
    if log.empty:
        raise ValueError(f"no rows for '{key}' in {path}")
    counts = log["model"].value_counts()
    model = model or ("FinBERT" if "FinBERT" in counts.index else counts.index[0])
    log = log[log["model"] == model]
    if log.empty:
        raise ValueError(f"no {model} rows for '{key}' in {path}")
    window = int(window) if window else int(log["window_days"].mode().iloc[0])
    log = log[log["window_days"] == window]
    log = log.sort_values("logged_at_utc").drop_duplicates("date", keep="last")
    pos, neg = log["share_pos"].astype(float), log["share_neg"].astype(float)
    frame = pd.DataFrame({
        "sent_mean": log["score_weighted"].astype(float).to_numpy(),
        "sent_count": log["n_articles"].astype(float).to_numpy(),
        "sent_std": np.sqrt(np.clip(pos + neg - (pos - neg) ** 2, 0, None)).to_numpy(),
    }, index=pd.DatetimeIndex(pd.to_datetime(log["date"].to_numpy()))).sort_index()
    info = {"model": model, "window": window, "days": len(frame),
            "first": frame.index.min(), "last": frame.index.max()}
    return frame, info


def load_headlines_csv(path: str) -> pd.DataFrame:
    """Read a [date, headline] CSV (extra columns ignored)."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or list(df.columns)[0]
    text_col = cols.get("headline") or cols.get("title") or list(df.columns)[1]
    return df.rename(columns={date_col: "date", text_col: "headline"})[["date", "headline"]]



# --------------------------------------------------------------------------- #
# Feature assembly: indicators + sentiment, aligned to trading days
# --------------------------------------------------------------------------- #
SENT_FEATURES = ["sent_mean", "sent_count", "sent_std", "sent_mom"]


def make_tabular_with_sentiment(data: pd.DataFrame, daily_sent: pd.DataFrame,
                                horizon: int = 1):
    """Like utils.make_tabular, but joins daily sentiment onto each trading day.

    Missing days (no news) get neutral sentiment 0 / count 0. Sentiment is only
    known at the END of a day, so we use day t's sentiment to predict the return
    from t to t+1 — no look-ahead.

    Returns X, y(next return), close, feature_names.
    """
    df = utils.add_indicators(data).copy()

    # Align sentiment to the price index (both are daily, tz-naive).
    ds = daily_sent.reindex(pd.to_datetime(df.index).normalize())
    ds.index = df.index
    ds["sent_mean"] = ds["sent_mean"].fillna(0.0)
    ds["sent_std"] = ds["sent_std"].fillna(0.0)
    ds["sent_count"] = ds["sent_count"].fillna(0.0)
    ds["sent_mom"] = ds["sent_mean"].diff(3).fillna(0.0)   # 3-day sentiment change

    for c in SENT_FEATURES:
        df[c] = ds[c].values

    df["target_ret"] = df["Close"].pct_change(horizon).shift(-horizon)
    df = df.dropna()

    feature_names = utils.FEATURE_COLUMNS + SENT_FEATURES
    X = df[feature_names].to_numpy(dtype="float32")
    y = df["target_ret"].to_numpy(dtype="float32")
    close = df["Close"].to_numpy(dtype="float32")
    return X, y, close, feature_names
