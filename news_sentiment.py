"""
news_sentiment.py — score news headlines, aggregate them, and log daily readings.

Scorers
-------
FinBERT (default)  ProsusAI/finbert, a BERT model fine-tuned on financial news.
                   Gives P(positive), P(neutral), P(negative) per headline; the
                   score is P(pos) - P(neg) in [-1, 1]. Runs locally on the CPU —
                   no API key. First use downloads ~440 MB from Hugging Face and
                   caches it; after that it works offline.
                   Install once:  py -3.10 -m pip install torch transformers
VADER (fallback)   General-purpose word lexicon: instant and tiny, but it misreads
                   finance phrasing ("cuts guidance", "beats estimates"). Used
                   automatically if FinBERT can't be loaded, and labelled as such.

Aggregation
-----------
The overall reading for a search is a weighted average of article scores:
recent articles count more (half-life = a third of the search window) and
articles naming the company/coin in the headline count 1.5x. SEC filings are
excluded — their titles ("8-K - Current report") carry no sentiment.

Logging
-------
Free news feeds only reach back weeks, which is why the earlier sentiment
backtest had too little history to find an edge. log_snapshot() appends one row
per name per day to sentiment_log.csv, building your own history over time so
sentiment_backtest.py can test the signal properly later.

Terminal:
    py -3.10 news_sentiment.py AAPL
    py -3.10 news_sentiment.py bitcoin --days 3 --model vader
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd

FINBERT_ID = os.environ.get("FINBERT_MODEL", "ProsusAI/finbert")
LOG_PATH = os.environ.get("SENTIMENT_LOG", "sentiment_log.csv")
LABELS = ("positive", "neutral", "negative")
NO_SENTIMENT_GROUPS = {"SEC filings"}


# --------------------------------------------------------------------------- #
# Scorers
# --------------------------------------------------------------------------- #
def _frame(p_pos, p_neu, p_neg, score, label, conf) -> pd.DataFrame:
    return pd.DataFrame({"p_pos": p_pos, "p_neu": p_neu, "p_neg": p_neg,
                         "score": score, "label": label, "confidence": conf})


class VaderScorer:
    name = "VADER"

    def __init__(self, note: str = ""):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.an = SentimentIntensityAnalyzer()
        self.note = note

    def score(self, texts) -> pd.DataFrame:
        texts = ["" if t is None else str(t) for t in texts]
        s = [self.an.polarity_scores(t) for t in texts]
        comp = np.array([x["compound"] for x in s], dtype=float)
        label = np.where(comp >= 0.05, "positive", np.where(comp <= -0.05, "negative", "neutral"))
        neu = np.array([x["neu"] for x in s], dtype=float)
        conf = np.where(label == "neutral", neu, np.abs(comp))
        return _frame([x["pos"] for x in s], neu, [x["neg"] for x in s], comp, label, conf)


class FinBertScorer:
    name = "FinBERT"

    def __init__(self, model_id: str | None = None):
        model_id = model_id or FINBERT_ID
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.idx = {lab: i for i, lab in id2label.items()}
        missing = set(LABELS) - set(self.idx)
        if missing:
            raise ValueError(f"model labels {sorted(self.idx)} lack {sorted(missing)}")
        self.note = ""

    def score(self, texts, batch_size: int = 16) -> pd.DataFrame:
        texts = ["" if t is None else str(t) for t in texts]
        if not texts:
            return _frame([], [], [], [], [], [])
        chunks = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
                logits = self.model(**enc).logits
                chunks.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        P = np.vstack(chunks)
        p_pos, p_neu, p_neg = (P[:, self.idx[k]] for k in ("positive", "neutral", "negative"))
        stacked = np.vstack([p_pos, p_neu, p_neg]).T
        label = np.array(LABELS)[stacked.argmax(axis=1)]
        return _frame(p_pos, p_neu, p_neg, p_pos - p_neg, label, stacked.max(axis=1))


@lru_cache(maxsize=4)
def get_scorer(prefer: str = "finbert"):
    """FinBERT if requested and loadable, otherwise VADER with a note saying why.
    Cached, so the model loads once per process."""
    if str(prefer).lower() == "finbert":
        try:
            return FinBertScorer()
        except ImportError:
            return VaderScorer(note="FinBERT needs PyTorch + transformers: "
                                    "py -3.10 -m pip install torch transformers")
        except Exception as exc:  # noqa: BLE001  (download/network/disk problems)
            return VaderScorer(note="FinBERT could not load (" + type(exc).__name__
                                    + ": " + str(exc).split("\n")[0][:140] + ")")
    return VaderScorer()


def finbert_cached() -> bool:
    """True if the FinBERT weights are already downloaded (no 440 MB wait)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(FINBERT_ID, "config.json")
        return isinstance(hit, str)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Articles -> scores -> aggregate
# --------------------------------------------------------------------------- #
def article_text(title: str, summary: str) -> str:
    title = (title or "").strip()
    summary = (summary or "").strip()
    return title + (". " + summary[:300] if summary else "")


def score_articles(df: pd.DataFrame, scorer) -> pd.DataFrame:
    """Adds sent_score / sent_label / sent_conf. SEC filings get label 'filing'."""
    out = df.copy()
    out["sent_score"] = np.nan
    out["sent_label"] = "filing"
    out["sent_conf"] = np.nan
    mask = ~out["group"].isin(NO_SENTIMENT_GROUPS)
    if mask.any():
        texts = [article_text(t, s) for t, s in zip(out.loc[mask, "title"], out.loc[mask, "summary"])]
        sc = scorer.score(texts)
        out.loc[mask, "sent_score"] = sc["score"].to_numpy()
        out.loc[mask, "sent_label"] = sc["label"].to_numpy()
        out.loc[mask, "sent_conf"] = sc["confidence"].to_numpy()
    return out


def aggregate(df: pd.DataFrame, days: int) -> dict:
    """Recency- and mention-weighted overall reading for a search."""
    d = df[df["sent_label"].isin(LABELS)]
    if d.empty:
        return {"n": 0, "score": float("nan"), "mean": float("nan"),
                "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "No data"}
    now = pd.Timestamp.now(tz="UTC")
    age = ((now - d["published"]).dt.total_seconds() / 86400.0).fillna(float(days)).clip(lower=0)
    half_life = max(0.5, days / 3.0)
    w = np.power(0.5, age / half_life) * np.where(d["in_title"].astype(bool), 1.5, 1.0)
    score = float(np.sum(w * d["sent_score"]) / np.sum(w))
    share = d["sent_label"].value_counts(normalize=True)
    pos, neu, neg = (float(share.get(k, 0.0)) for k in LABELS)
    if score >= 0.15:
        label = "Positive"
    elif score <= -0.15:
        label = "Negative"
    elif pos >= 0.25 and neg >= 0.25:
        label = "Mixed"
    else:
        label = "Neutral"
    return {"n": int(len(d)), "score": score, "mean": float(d["sent_score"].mean()),
            "pos": pos, "neu": neu, "neg": neg, "label": label}


# --------------------------------------------------------------------------- #
# Daily log (your own sentiment history)
# --------------------------------------------------------------------------- #
def log_key(kind: str, symbol, raw: str) -> str:
    return str(symbol).upper() if kind != "keyword" and symbol else str(raw).strip().lower()


def log_snapshot(key: str, label: str, kind: str, days: int, model: str, agg: dict,
                 path: str = LOG_PATH) -> pd.DataFrame:
    """Upsert today's reading (one row per name / window / model / UTC day)."""
    now = datetime.now(timezone.utc)
    row = {"date": now.strftime("%Y-%m-%d"), "key": key, "label": label, "kind": kind,
           "window_days": int(days), "model": model, "n_articles": agg["n"],
           "score_weighted": round(agg["score"], 4), "score_mean": round(agg["mean"], 4),
           "share_pos": round(agg["pos"], 4), "share_neu": round(agg["neu"], 4),
           "share_neg": round(agg["neg"], 4), "logged_at_utc": now.isoformat(timespec="seconds")}
    if os.path.exists(path):
        log = pd.read_csv(path)
        same = ((log["date"] == row["date"]) & (log["key"] == key)
                & (log["window_days"] == row["window_days"]) & (log["model"] == model))
        log = pd.concat([log[~same], pd.DataFrame([row])], ignore_index=True)
    else:
        log = pd.DataFrame([row])
    log.sort_values(["key", "date"]).to_csv(path, index=False)
    return log


def load_history(key: str, model: str | None = None, path: str = LOG_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    log = pd.read_csv(path)
    log = log[log["key"] == key]
    if model:
        log = log[log["model"] == model]
    return log.sort_values("date")


# --------------------------------------------------------------------------- #
# Terminal use
# --------------------------------------------------------------------------- #
def main():
    import news_feeds as NF
    ap = argparse.ArgumentParser(description="Score news sentiment for a ticker, crypto or topic.")
    ap.add_argument("query")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--model", choices=["finbert", "vader"], default="finbert")
    ap.add_argument("--log", action="store_true", help=f"append today's reading to {LOG_PATH}")
    a = ap.parse_args()

    q, df, status = NF.search(a.query, None, a.days, a.limit)
    scorer = get_scorer(a.model)
    print(f"\nQuery: {q.label} [{q.kind}]   model: {scorer.name}"
          + (f"   ({scorer.note})" if scorer.note else ""))
    if df.empty:
        print("No articles found.\n" + status.to_string(index=False))
        return
    df = score_articles(df, scorer)
    agg = aggregate(df, a.days)
    print(f"Overall: {agg['label']}  score {agg['score']:+.2f}  "
          f"({agg['pos']:.0%} pos / {agg['neu']:.0%} neu / {agg['neg']:.0%} neg, n={agg['n']})\n")
    for _, r in df.iterrows():
        tag = r["sent_label"] if r["sent_label"] == "filing" else f"{r['sent_label']:<8} {r['sent_score']:+.2f}"
        print(f"  [{tag:>15}]  {r['title'][:100]}")
    if a.log:
        log_snapshot(log_key(q.kind, q.symbol, q.raw), q.label, q.kind, a.days, scorer.name, agg)
        print(f"\nLogged to {LOG_PATH}")


if __name__ == "__main__":
    main()
