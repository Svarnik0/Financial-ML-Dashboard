# Improving accuracy + new model families

> **Note (layout change):** the experiment scripts mentioned here — `compare_models.py`,
> `model_trees.py`, `model_transformer.py`, `walkforward.py` and others — now live in the
> `test/` folder. Run them from the project folder, e.g. `py -3.10 test/compare_models.py`.

This note covers (1) what the three papers you sent actually do, (2) the
accuracy techniques the broader literature supports, and (3) the new model
families I added — tree-based, CNN, Transformer — and how to use them. Read the
"biggest wins" section first; the model zoo matters less than the methodology.

---

## 1. What your three sources use

**Paper 1 — "comparison of KNN / Linear Regression / SVR / Decision Tree / LSTM"
(Procedia CS, S1877050922020993).** Compares five classic models on OHLC-style
inputs with Min-Max scaling. LSTM came out best (SMAPE ~1.6). **But every model,
LSTM included, had a negative average R² (−0.11)** — meaning on average they did
worse than just predicting the mean — and the test set was only 8 days with
rows randomly allocated to train/test (invalid for time series). The honest
takeaway isn't "LSTM wins", it's "none of these beat a trivial baseline, and the
evaluation was too weak to tell." That shapes the recommendations below.

**Paper 2 — "(2D)²PCA + Deep Neural Network" (Multimedia Tools, s11042-016-4159-7).**
Treats the price chart as 2-D data, applies two-directional 2-D PCA for feature
extraction, then a DNN. Reported large Hit-Rate gains over an RBF network (+4.8%)
and a plain RNN (+15.6%) at window size 20. Main lesson: **feature
extraction / dimensionality reduction before the model helped more than the
choice of network.** (Full method is paywalled; this is from the abstract.)

**Paper 3 — Shah, Vaidya & Shah, "A comprehensive review on multiple hybrid
deep learning approaches for stock prediction" (*Intelligent Systems with
Applications*, 2022, S2667305322000497).** A review of ARIMA, LSTM, CNN and
their hybrids (MI-LSTM, Bi-LSTM, LSTM-DRNN, GC-CNN, CNN-LSTM, CNN-TLSTM,
CNN-BiLSTM). Its conclusions:
- ARIMA underperforms the deep-learning models.
- **LSTM / hybrid-LSTM are best at predicting the price *level*; CNN /
  hybrid-CNN are best at predicting the *trend/direction*.** (This is exactly why
  the repo now reports both RMSE *and* directional accuracy — they measure those
  two different strengths.)
- **The CNN-LSTM hybrid is the standout** — CNN extracts rapid/local changes,
  LSTM models the sequence — and it does especially well on higher-frequency
  (intraday) data. This is the direct motivation for `model_hybrid.py`.
- It devotes a section to **sentiment analysis (NLP on news/social media)** as
  important for short-term trading — reinforcing recommendation #7 below.

I also pulled from a feature-selection review in *Financial Innovation* (2022)
for the feature-engineering points.

---

## 2. The biggest accuracy wins (do these before adding models)

Ranked by expected impact. Most are about **methodology, not architecture** —
which is exactly what Paper 1's negative R² is screaming about.

1. **Predict returns, not price levels.** Price is near-non-stationary; a model
   can post a beautiful R² just by echoing today's price one day later. Daily
   returns force it to predict the genuinely hard part. All the new models here
   predict next-day return. *(Implemented in `utils.make_tabular`.)*

2. **Always compare against a naive baseline.** "Tomorrow = today" (zero return)
   is the bar. If a model can't beat its RMSE and get directional accuracy
   above ~0.5, it has learned nothing. Paper 1 never did this. *(Implemented:
   `utils.persistence_baseline`, shown in the leaderboard.)*

3. **Score directional accuracy, not just RMSE.** For trading, being right on
   up/down matters more than a small squared error. A tiny RMSE on a persistence
   model is worthless. *(Implemented: `utils.directional_accuracy`.)*

4. **Walk-forward (rolling) validation, not one fixed split.** Train on a
   window, test on the next block, roll forward, average. A single 80/20 split
   (what the repo does now) can be a lucky or unlucky regime. This is the single
   biggest credibility fix after predicting returns. *(Sketch in section 4.)*

5. **No data leakage in scaling.** Fit scalers on the training slice only — the
   original fit on the whole series. *(Already fixed across the repo.)*

6. **Feature selection / extraction.** Both Paper 2 and the surveys find this
   helps as much as the model. Use the tree models' feature importances to prune
   inputs; consider PCA/autoencoder compression (Paper 2's angle). *(Tree
   importances are exposed in `model_trees`.)*

7. **Richer inputs.** The surveys consistently find lift from adding: other
   tickers / index levels (market context), macro series, and especially
   **news/sentiment**. Your project already has a news feed — turning that into a
   daily sentiment feature is probably higher-value than any architecture change.

8. **Ensemble the models.** Averaging tree + LSTM + CNN predictions, or stacking
   them, almost always beats the best single model (lower variance). Cheap to do
   once the models share the return/Test/Pred interface — which they now do.

9. **Tune hyperparameters properly** (Optuna / grid search with walk-forward
   CV), and **regularize** (dropout, early stopping, weight decay). Early
   stopping is already wired into the deep models.

10. **Be honest about the ceiling.** Daily price direction on liquid stocks is
    close to a random walk. ~52–55% directional accuracy *out of sample* is a
    genuinely good result; anything claiming 95%+ is almost always leakage.

---

## 3. The new model families

All live alongside the LSTM and share the same `utils` feature pipeline and the
same `DataFrame({"Test":…, "Pred":…})` return shape, so they're drop-in. Each
also stashes metrics (and trees stash feature importances) in `out.attrs`.

| File | Model | Why it's here |
|------|-------|---------------|
| `model_trees.py` | XGBoost / RandomForest / HistGB | Fast, strong tabular baseline; gives feature importances. Surveys rate tree ensembles highly for their low variance. |
| `model_cnn.py` | 1D-CNN | Learns local chart shapes (breakouts, spikes) via sliding filters; fast; the "C" in the popular CNN-LSTM hybrids. |
| `model_transformer.py` | Transformer encoder | Self-attention relates any two days directly — better long-range modelling than recurrence. Current SOTA for sequences. |
| `model_hybrid.py` | CNN-LSTM hybrid | The model Paper 3 recommends: CNN front-end for local patterns + LSTM back-end for sequence memory. |

**Run the bake-off** (prints a leaderboard vs. the baseline + top features):

```bash
python compare_models.py                 # real data (needs Yahoo access)
__SYNTHETIC__=1 python compare_models.py  # offline smoke test, fake data
```

Or use the **"Model Comparison"** panel I added to the Streamlit dashboard: pick
a ticker and which models to run, and it shows the leaderboard and each model's
actual-vs-predicted chart.

### A note on what you'll see
On a pure random walk (the synthetic smoke test), **all models sit right on top
of the no-change baseline** — RMSE ~equal, directional accuracy ~0.50, R² ~0.
That's correct, not a bug: you can't predict noise. On real data you're looking
for a model that edges *below* the baseline RMSE and *above* 0.5 directional
accuracy, consistently, across walk-forward folds. The Transformer in particular
needed gradient clipping + target standardisation to train stably on the tiny
return targets — noted in the code.

---

## 4. Walk-forward validation (the next thing I'd implement)

Replace the single split with:

```
folds = []
for k in range(n_folds):
    train = data[: split_start + k*step]
    test  = data[split_start + k*step : split_start + (k+1)*step]
    fit on train, predict test, record RMSE / DirAcc
report mean ± std across folds
```

The `std` across folds tells you whether a model is *reliably* better or just
got a good split. I left this out of the first pass to keep the diff focused —
say the word and I'll wire it into `compare_models.py`.

---

## 5. Suggested order of work

1. Add a sentiment feature from the existing news feed.
2. Add walk-forward validation to `compare_models.py`.
3. Run the bake-off on 5–10 tickers; keep whatever beats the baseline.
4. Ensemble the survivors.
5. Only then spend time tuning the Transformer/LSTM depth & width.

Architecture is step 5 for a reason — on this problem, data and evaluation
discipline move the needle far more than swapping LSTM for a Transformer.
