"""
verdict.py — turn the separate signals into one actionable call.

The rest of the project measures things in isolation (momentum rank, volatility
forecast, direction). An investor still has to answer a single question: *given
all of that, what do I do with this name, and how much?* This module combines
the signals into a stance (Overweight / Neutral / Avoid), a volatility-targeted
position size, and a plain-language rationale.

It is intentionally conservative and transparent:

  * Momentum (cross-sectional) is the signal with a real, cost-surviving edge in
    this project, so it carries the most weight.
  * Trend (distance from the 200-day average) and the market regime are secondary
    confirmations.
  * Absolute direction is deliberately NOT trusted as a strong input — the whole
    project shows it is ~efficient (~54%). It only nudges the score.
  * Volatility is used for SIZING, not direction: a higher forecast vol means a
    smaller position for the same risk budget (vol targeting).

Nothing here is financial advice — it is a research tool that makes its reasoning
explicit so a human can agree or disagree with each piece.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import utils


# --------------------------------------------------------------------------- #
# Small universes used as the cross-sectional peer set
# --------------------------------------------------------------------------- #
EQUITY_PEERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "AVGO", "ORCL", "CRM",
    "ADBE", "JPM", "BAC", "WFC", "GS", "MS", "JNJ", "UNH", "PFE", "MRK",
    "ABBV", "LLY", "PG", "KO", "PEP", "WMT", "COST", "MCD", "NKE", "HD",
    "XOM", "CVX", "CAT", "BA", "GE", "HON", "VZ", "T", "NEE", "DUK", "SO",
]
# A broad set of liquid coins (all quoted -USD on Yahoo). download_prices skips
# any that fail, so the occasional renamed/delisted symbol is harmless.
CRYPTO_PEERS = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD", "ADA-USD",
    "DOGE-USD", "AVAX-USD", "DOT-USD", "LINK-USD", "MATIC-USD", "POL-USD",
    "LTC-USD", "TRX-USD", "BCH-USD", "XLM-USD", "ATOM-USD", "UNI-USD",
    "ETC-USD", "FIL-USD", "APT-USD", "ARB-USD", "OP-USD", "NEAR-USD",
    "ICP-USD", "HBAR-USD", "VET-USD", "ALGO-USD", "AAVE-USD", "MKR-USD",
    "INJ-USD", "RNDR-USD", "XMR-USD", "XTZ-USD",
]

# Quote currencies that mark a ticker as crypto (Yahoo uses the -QUOTE form).
_CRYPTO_QUOTES = ("-USD", "-USDT", "-USDC", "-EUR", "-GBP")


def is_crypto(ticker: str) -> bool:
    t = str(ticker).upper()
    return any(t.endswith(q) for q in _CRYPTO_QUOTES)


def crypto_universe() -> list:
    """The crypto peer/ranking universe. A single place to widen coverage later
    (e.g. swap in a live top-N-by-market-cap fetch with this as the fallback)."""
    return list(CRYPTO_PEERS)


# --------------------------------------------------------------------------- #
# Component signals
# --------------------------------------------------------------------------- #
def _trailing_momentum(close: pd.Series) -> float:
    """Classic 12-1 momentum (skip the most recent month). Falls back to shorter
    windows when there isn't enough history."""
    c = close.dropna()
    n = len(c)
    if n >= 252:
        return float(c.iloc[-21] / c.iloc[-252] - 1.0)
    if n >= 132:
        return float(c.iloc[-11] / c.iloc[-132] - 1.0)
    if n >= 22:
        return float(c.iloc[-1] / c.iloc[-22] - 1.0)
    return float("nan")


def momentum_percentile(ticker: str, peers, start, end) -> tuple[float, int]:
    """Where this name's trailing momentum ranks within its peer universe.

    Returns (percentile in [0,1], n_peers_used). Peers that fail to download are
    simply skipped (downloads are cached, so this is cheap after the first run).
    """
    scores = {}
    universe = list(dict.fromkeys([ticker] + list(peers)))  # ticker first, dedup
    for sym in universe:
        try:
            px = utils.download_prices(sym, start, end)
            col = "Adj Close" if "Adj Close" in px.columns else "Close"
            m = _trailing_momentum(px[col])
            if np.isfinite(m):
                scores[sym] = m
        except Exception:
            continue
    if ticker not in scores or len(scores) < 3:
        return float("nan"), len(scores)
    vals = pd.Series(scores)
    pct = float((vals < vals[ticker]).mean())   # fraction of peers below us
    return pct, len(scores)


def trend_signal(close: pd.Series) -> tuple[float, float]:
    """Distance from the 200-day moving average, clipped to +/-15%.

    Returns (score in [-1,1], raw distance as a fraction)."""
    c = close.dropna()
    win = min(200, max(50, len(c) // 2))
    ma = c.rolling(win).mean().iloc[-1]
    if not np.isfinite(ma) or ma == 0:
        return 0.0, float("nan")
    dist = float(c.iloc[-1] / ma - 1.0)
    return float(np.clip(dist / 0.15, -1.0, 1.0)), dist


def market_regime(start, end, benchmark: str = "SPY") -> dict:
    """Simple risk-on / caution / risk-off read from a benchmark vs its 200-day
    average and its recent trend."""
    try:
        px = utils.download_prices(benchmark, start, end)
        col = "Adj Close" if "Adj Close" in px.columns else "Close"
        c = px[col].dropna()
        score, dist = trend_signal(c)
        ret60 = float(c.iloc[-1] / c.iloc[-60] - 1.0) if len(c) >= 60 else float("nan")
        if score > 0.15:
            state = "risk-on"
        elif score < -0.15:
            state = "risk-off"
        else:
            state = "caution"
        return {"state": state, "score": score, "dist": dist,
                "ret60": ret60, "benchmark": benchmark, "ok": True}
    except Exception as exc:  # noqa: BLE001
        return {"state": "unknown", "score": 0.0, "dist": float("nan"),
                "ret60": float("nan"), "benchmark": benchmark, "ok": False,
                "error": str(exc)}


# --------------------------------------------------------------------------- #
# The verdict
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    ticker: str
    stance: str                      # Overweight / Neutral / Avoid
    composite: float                 # [-1, 1]
    mom_pct: float                   # [0, 1] or nan
    trend_dist: float                # fraction vs 200dma
    regime: dict
    exp_vol: float                   # annualized %, or nan
    weight: float                    # suggested fraction of the risk budget [0,1]
    dollars: float                   # suggested $ (0 if no account size given)
    reasons: list = field(default_factory=list)


def _band(comp: float) -> str:
    if comp >= 0.30:
        return "Overweight"
    if comp <= -0.20:
        return "Avoid"
    return "Neutral"


def build_verdict(ticker, start, end, exp_vol=None, account=0.0,
                  target_vol=15.0, use_vix=True):
    """Combine the signals into a single stance + size.

    Parameters
    ----------
    exp_vol : float or None
        Expected annualized volatility (%). If None, it is forecast here via
        vol_model. Passing it in avoids re-training when the caller already has it.
    account : float
        Account size for the dollar suggestion (0 -> only a weight is returned).
    target_vol : float
        Per-position annualized volatility budget (%). Position size = target/exp.
    """
    crypto = is_crypto(ticker)
    peers = CRYPTO_PEERS if crypto else EQUITY_PEERS
    benchmark = "BTC-USD" if crypto else "SPY"

    px = utils.download_prices(ticker, start, end)
    col = "Adj Close" if "Adj Close" in px.columns else "Close"
    close = px[col]

    mom_pct, n_peers = momentum_percentile(ticker, peers, start, end)
    trend_score, trend_dist = trend_signal(close)
    regime = market_regime(start, end, benchmark)

    # Sub-scores in [-1, 1]
    mom_score = (2 * mom_pct - 1) if np.isfinite(mom_pct) else 0.0
    regime_score = regime["score"]

    # Weighted blend — momentum dominates (it is the signal with a real edge).
    weights = {"mom": 0.55, "trend": 0.25, "regime": 0.20}
    composite = (weights["mom"] * mom_score
                 + weights["trend"] * trend_score
                 + weights["regime"] * regime_score)
    composite = float(np.clip(composite, -1.0, 1.0))
    stance = _band(composite)

    # Expected volatility (for sizing)
    if exp_vol is None:
        try:
            import vol_model
            _, next_fc, _ = vol_model.predict_vol_series(
                ticker, start, end, horizon=21, use_vix=use_vix)
            exp_vol = float(next_fc)
        except Exception:
            exp_vol = float("nan")

    # Volatility targeting: weight = target / expected, capped at 1x (no leverage).
    if np.isfinite(exp_vol) and exp_vol > 0:
        raw_w = target_vol / exp_vol
    else:
        raw_w = 0.0
    conviction = {"Overweight": 1.0, "Neutral": 0.5, "Avoid": 0.0}[stance]
    weight = float(np.clip(raw_w, 0.0, 1.0) * conviction)
    dollars = float(weight * account)

    # Plain-language rationale
    reasons = []
    if np.isfinite(mom_pct):
        reasons.append(
            f"Momentum is stronger than {mom_pct*100:.0f}% of {n_peers} peers "
            f"({'strong' if mom_pct > 0.66 else 'weak' if mom_pct < 0.33 else 'middling'}).")
    else:
        reasons.append("Momentum percentile unavailable (not enough peer data).")
    if np.isfinite(trend_dist):
        side = "above" if trend_dist >= 0 else "below"
        reasons.append(f"Price is {abs(trend_dist)*100:.0f}% {side} its 200-day average.")
    if regime["ok"]:
        reasons.append(f"Market regime is {regime['state']} "
                       f"({regime['benchmark']} vs its 200-day trend).")
    else:
        reasons.append("Market regime unavailable (benchmark download failed).")
    if np.isfinite(exp_vol):
        reasons.append(f"Expected volatility ~{exp_vol:.0f}% annualized → "
                       f"risk-targeted weight {weight*100:.0f}% of the budget.")

    return Verdict(ticker=ticker.upper(), stance=stance, composite=composite,
                   mom_pct=mom_pct, trend_dist=trend_dist, regime=regime,
                   exp_vol=float(exp_vol), weight=weight, dollars=dollars,
                   reasons=reasons)
