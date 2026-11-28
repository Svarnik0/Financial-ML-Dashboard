# Quant Research Desk — stocks & crypto

A Streamlit dashboard that works as an evidence-first investment advisor: a
Verdict (Overweight / Neutral / Avoid with a volatility-targeted position size),
a backtest of following those calls, a cross-sectional momentum strategy,
volatility and price forecasts, and a multi-source news feed scored with FinBERT.
Every signal was tested out-of-sample and net of costs; the dashboard's Overview
page lists what works, what's unproven and what doesn't.

## Run it

From the project folder, in the Anaconda prompt:

```
py -3.10 -m pip install -r requirements.txt
py -3.10 -m streamlit run dashboard.py
```

After changing any file, fully restart Streamlit (Ctrl+C, run again) and
hard-refresh the browser (Ctrl+F5) — older Streamlit versions can keep serving
the previous code.

To check everything still works without the dashboard (offline, ~10 seconds):

```
py -3.10 test/smoke_test.py
```

## Project layout

```
Financial Dashboard/
├── dashboard.py          the Streamlit app (all pages)
├── utils.py              downloads (cached), indicators, model helpers
├── verdict.py            Verdict: momentum + trend + regime -> stance + size
├── advisor_backtest.py   replays the Verdict through history vs buy-and-hold
├── direction_backtest.py cross-sectional momentum strategy (Strategy page)
├── features2.py          feature set for the momentum strategy
├── universe.py           S&P 500 ticker list (+ offline fallback)
├── vol_model.py          volatility forecasts (Volatility page, Verdict sizing)
├── model_cnn.py          CNN model + windowing used by the CNN-LSTM
├── model_hybrid.py       CNN-LSTM price forecasts (Predictions page)
├── news_feeds.py         multi-source news search (News page)
├── news_sentiment.py     FinBERT / VADER sentiment + daily log (News, Verdict)
├── sentiment_log.csv     your daily sentiment history (written by the app)
├── requirements.txt
├── .streamlit/
│   └── config.toml       the dark purple theme (must live in this folder)
└── test/                 tests, debugging tools and research experiments
                          — see test/README.md
```

## Command-line tools

```
py -3.10 news_feeds.py AAPL                   # search news feeds (no dashboard)
py -3.10 news_sentiment.py AAPL               # ...and score them with FinBERT
py -3.10 news_sentiment.py bitcoin --log      # ...and save today's reading to the log
py -3.10 test/smoke_test.py                   # offline check of every module
py -3.10 test/debug_forecast.py AAPL CAT      # find where a price forecast breaks
py -3.10 test/sentiment_backtest.py --selftest                     # plumbing check
py -3.10 test/sentiment_backtest.py --log sentiment_log.csv AAPL   # test your log
```

**News.** Searches Google News, Yahoo Finance / Seeking Alpha ticker feeds, market
press, crypto press and SEC filings (Reddit optional) — no API keys. Some public
feeds occasionally refuse automated readers; the tools report which ones answered.
If the SEC feed is refused, set `SEC_USER_AGENT="Your Name your@email.com"`.

**Sentiment.** Every headline is scored positive / neutral / negative by FinBERT
(`ProsusAI/finbert`, trained on financial news), with VADER as an automatic
fallback. FinBERT runs locally with no API key; the first use downloads ~440 MB.
`sentiment_log.csv` keeps one reading per name per day — free feeds only reach
back a few weeks, so this log builds the history `test/sentiment_backtest.py`
needs (about 60 trading days minimum). Until it proves itself, sentiment is shown
as context only and is not part of the Verdict score.

---

# History: what was wrong in the original project

This project started as a set of LSTM scripts (`LSTM_stock.py`, `LSTM_volume.py`,
`LSTM_RSI.py`, `LSTM_MACD.py`, run by `main.py`). Those have since been removed —
the CNN-LSTM in `model_hybrid.py` replaced them — but the review below is kept
because it explains the fixes that the current code is built on.

## Code review — what was wrong and what changed

## Blocking bugs (the app could not run as-is on a current stack)

1. **yfinance now returns MultiIndex columns.** A download gives columns like
   `('Close', 'AAPL')`, so `data.Close` returns a *DataFrame*, not a Series, and
   `data['Adj Close']` can `KeyError`. Every script assumed flat columns.
   → Fixed centrally in `utils.download_prices()` (flattens columns, guarantees
   an `Adj Close`).

2. **`pandas_ta` is broken on numpy 2.x.** It does `from numpy import NaN`,
   which was removed in numpy 2.0 — importing it crashes the whole app.
   → Removed the dependency; RSI/EMA/MACD are computed in `utils.py` with plain
   pandas (Wilder's RSI, standard EMA/MACD).

3. **Keras 2 → Keras 3.** TensorFlow 2.16+ ships Keras 3, which changed enough
   that the old `input_shape=` first-layer style warns and some imports moved.
   → Models built with an explicit `Input` layer via `utils.build_lstm()`.

4. **`selectbox` was given a `set`.** `st.selectbox("DashBoards", {...})` — a set
   has no defined order, so the menu order changed run to run.
   → Now a list.

5. **Circular import.** `main` imported `dashboard` and `dashboard` imported
   `main`. → `main` no longer imports `dashboard` (one-way now).

6. **Hard-coded Windows path** in `main.boot()` (`C:/Users/Nick/...`) plus a
   `subprocess` call to launch Streamlit. → Removed; you launch with
   `streamlit run dashboard.py`.

## Correctness bugs (it "ran" but the numbers were wrong/misleading)

7. **Data leakage.** Scalers were fit on the *entire* series before the
   train/test split, so test-set min/max leaked into training. Results looked
   better than they are. → Scalers are fit on the **train slice only**.

8. **Predictions never inverse-transformed.** The models returned 0–1 scaled
   values, so the "price" chart wasn't in dollars and the "RSI" chart wasn't on
   0–100. → All outputs are inverse-transformed back to real units.

9. **Threaded training did nothing useful.** `main.train()` spawned threads and
   did `progress += 1` on a variable passed *by value*, so the progress bar
   never moved; and training several Keras models concurrently in one process
   shares TF state and isn't thread-safe. → Sequential run with a progress bar
   that actually advances.

10. **Dead code that would crash if reached.** `data.head(10)` / `.head(20)`
    results were thrown away; the MACD branch in the original `train()` had an
    unreachable/428 progress path. → Cleaned up.

## Hygiene

11. **Secrets in source.** `config.py` committed live-looking Twitter keys and
    `dashboard.py` hard-coded an Alpha Vantage key. → Loaded from
    `st.secrets` / environment; `.streamlit/secrets.toml` is git-ignored.

12. **Duplicated logic** across the four model files (download, scale, window,
    split). → Centralized in `utils.py` so a fix lands everywhere.

13. **No reproducibility.** → `utils.set_seed()` seeds python/numpy/TF.

14. **Fragile fundamentals/news** could crash the page. → Wrapped in try/except
    so a flaky feed degrades to a warning.

## Modelling notes (not bugs, but worth knowing)

- On near-random-walk price data, an LSTM tends to learn **persistence** (predict
  ≈ last value). The charts will look like a lagged copy of the input. That's
  expected, not a sign the code is wrong — beating a naïve baseline on raw prices
  is genuinely hard. Consider predicting **returns** rather than price levels,
  and comparing against a naïve "tomorrow = today" baseline before trusting any
  model.
- `EMAM`/`EMAS` use 100/150-day windows, so short date ranges drop a lot of rows
  to `dropna()`. Give it a few years of data.

## One file I did not touch

- **`test.py`** brute-forces the trailing characters of a `mega.nz` folder link
  by requesting candidate URLs until one returns HTTP 200. That's a tool for
  guessing access to someone's file-share folder, so I left it out of the
  upgrade. If you have a legitimate need (e.g. checking your *own* links), happy
  to help rethink that differently.
