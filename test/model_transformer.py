"""
model_transformer.py — Transformer encoder for the look-back window.

Why a Transformer
-----------------
Self-attention lets every day in the window attend to every other day directly,
so long-range dependencies don't have to survive being passed step-by-step
through a recurrent chain (the thing LSTMs struggle with on long windows).
Transformers are the current state of the art for sequence modelling and are
increasingly applied to financial series; this is a compact encoder-only
regressor you can benchmark against the LSTM and CNN.

Notes
-----
* Same windowed, indicator-based input and next-return target as model_cnn, so
  all three deep models are directly comparable.
* Uses a learned positional encoding + a couple of MultiHeadAttention blocks,
  then global pooling and a regression head. Built with the Keras functional API
  (works on Keras 2 and Keras 3).
"""

from __future__ import annotations

import os as _os, sys as _sys  # test/ scripts import the app modules one folder up
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import pandas as pd

import utils
from model_cnn import _make_windowed_return_data, BACKCANDLES


def _transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout):
    from keras import layers
    # Multi-head self-attention block with residual connection.
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs
    # Feed-forward block with residual connection.
    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(inputs.shape[-1], kernel_size=1)(x)
    return x + res


class _PositionalEmbedding:
    """Factory for a learned positional-encoding layer that is added to a
    d_model-projected sequence. Implemented as a tiny Layer subclass so it works
    identically on Keras 2 and Keras 3 without Lambda/keras.ops quirks."""

    def __new__(cls, backcandles, d_model):
        from keras import layers
        import tensorflow as tf

        class PosEmb(layers.Layer):
            def __init__(self, length, dim, **kw):
                super().__init__(**kw)
                self.pos = layers.Embedding(input_dim=length, output_dim=dim)
                self.length = length

            def call(self, x):
                positions = tf.range(start=0, limit=self.length, delta=1)
                return x + self.pos(positions)

        return PosEmb(backcandles, d_model)


def _build_transformer(backcandles, n_features,
                       d_model=32, num_heads=2, ff_dim=64,
                       num_blocks=2, dropout=0.1):
    from keras import layers, Model

    inp = layers.Input(shape=(backcandles, n_features))
    # Project raw features up to a stable model dimension FIRST, then add
    # positional info of the SAME scale. Adding a positional embedding directly
    # to raw features (as the first draft did) let the positions dominate and
    # made training blow up — projecting first keeps magnitudes controlled.
    x = layers.Dense(d_model)(inp)
    x = _PositionalEmbedding(backcandles, d_model)(x)

    for _ in range(num_blocks):
        x = _transformer_encoder(x, head_size=d_model, num_heads=num_heads,
                                 ff_dim=ff_dim, dropout=dropout)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="linear")(x)

    model = Model(inp, out)
    # Gradient clipping keeps attention from blowing up on tiny, noisy return
    # targets — Transformers are far more sensitive to this than LSTMs/CNNs.
    from keras.optimizers import Adam
    model.compile(optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
                  loss="mse", metrics=["mae"])
    return model


def predict_transformer(stock: str, start, end) -> pd.DataFrame:
    utils.set_seed(10)
    data = utils.download_prices(stock, start, end)
    X_train, X_test, y_train, y_test, close_test = _make_windowed_return_data(data)

    # Standardise the target so the network trains on unit-variance values
    # (raw daily returns are ~0.01, too small for stable optimisation), then
    # invert the scaling on the predictions.
    from sklearn.preprocessing import StandardScaler
    y_scaler = StandardScaler().fit(y_train)
    y_train_s = y_scaler.transform(y_train)

    model = _build_transformer(BACKCANDLES, n_features=len(utils.FEATURE_COLUMNS))
    y_pred_s = utils.fit_predict(model, X_train, y_train_s, X_test)
    y_pred = y_scaler.inverse_transform(y_pred_s).flatten()

    true_price = close_test * (1.0 + y_test.flatten())
    pred_price = close_test * (1.0 + y_pred)
    out = pd.DataFrame({"Test": true_price, "Pred": pred_price})
    out.attrs["metrics"] = utils.regression_metrics(y_test, y_pred)
    return out
