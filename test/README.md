# test/ — tests, debugging tools and research experiments

Nothing in this folder is needed to run the dashboard. These scripts check that
the app works, debug it, and hold the experiments that produced the findings on
the dashboard's Overview page.

**Always run them from the project folder** (the one containing `dashboard.py`),
so they share the price cache and `sentiment_log.csv`:

```
cd "C:\Users\Nick\PycharmProjects\Financial Dashboard"
py -3.10 test/smoke_test.py
```

## Tests & debugging

| Script | What it does |
|---|---|
| `smoke_test.py` | **Run this after any change.** Offline check of every core module (prices, forecasts, volatility, Verdict, Advisor Backtest, Strategy, news search, sentiment) on fake data. No network; prints PASS/FAIL per check. |
| `debug_forecast.py` | Walks the CNN-LSTM forecast pipeline step by step on real data and shows where NaN appears. `py -3.10 test/debug_forecast.py AAPL CAT` |
| `sentiment_backtest.py` | Does news sentiment improve predictions? Three modes: `--selftest` (offline plumbing check), `--log sentiment_log.csv AAPL` (your daily log; needs ~60 trading days), `--news test/headlines.csv --finbert AAPL 2026-01-01 2026-11-27` (a headlines CSV). Prints a margin of error. |

## Data & tools for the tests

| File | What it is |
|---|---|
| `fetch_headlines.py` | Downloads ~12 months of dated headlines from Finnhub (free key) for `sentiment_backtest.py --news`. |
| `config.py` | Reads the optional Alpha Vantage key for `fetch_headlines.py` from the environment. |
| `headlines.csv` | Your Finnhub headline download (2026). Input for `sentiment_backtest.py --news test/headlines.csv`. |

## Research experiments

These established what works and what doesn't (see the dashboard's Overview).
They need live market data.

| Script | Question it answers |
|---|---|
| `compare_models.py` | Which model family is best on one ticker? (the bake-off that picked the CNN-LSTM) |
| `walkforward.py` | Do the models hold up under rolling walk-forward validation? |
| `horizon_scan.py` | Is direction more predictable over longer horizons? |
| `direction_methods.py` | Do three literature-backed ideas sharpen direction prediction? |
| `direction_proba.py` | Can we predict the *probability* of up/down, and are those probabilities honest? |
| `three_class.py` | Does an up / down / stable classification work better? |
| `tb_backtest.py` | Does triple-barrier labeling beat a fixed-horizon label? |
| `feature_explore.py` | Screens a broad set of candidate features for predictive power. |
| `feature_select.py` | Does a leaner feature set hold up? |
| `macro_features.py` | Does cross-asset / macro context help? |
| `vol_strategy.py` | How does volatility relate to direction and movement? |
| `combined_strategy.py` | The combined momentum + volatility strategy (v2). |

Shared helpers used by the scripts above: `sentiment.py` (sentiment features),
`model_trees.py` (gradient-boosted trees / random forest), `model_transformer.py`
(Transformer model), `labeling.py` (triple-barrier labels).
