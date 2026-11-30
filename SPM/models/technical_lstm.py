"""
models/technical_lstm.py — Model 2: LSTM + Temporal Attention for technical indicators.

Architecture:
  Input (lookback, n_features)
    → Stacked Bidirectional LSTM layers with recurrent dropout
    → Optional temporal self-attention (Bahdanau-style)
    → Dense head with BatchNorm + Dropout
    → Softmax over NUM_CLASSES buckets

Training includes:
  • ReduceLROnPlateau
  • EarlyStopping with restore_best_weights
  • Class-weight balancing
  • Out-of-fold proba generation for meta-model
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.optimizers import Adam
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import joblib

from config import CFG, NUM_CLASSES, MODELS_DIR


# ─── Temporal Attention Layer ─────────────────────────────────────────────────

class TemporalAttention(layers.Layer):
    """
    Bahdanau-style additive attention over LSTM time steps.
    Returns context vector (weighted sum) instead of last hidden state.
    This lets the model focus on the most informative timesteps.
    """

    def __init__(self, units: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.W  = layers.Dense(units, use_bias=False)
        self.V  = layers.Dense(1, use_bias=False)

    def call(self, encoder_output: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        # encoder_output: (batch, T, H)
        score   = self.V(tf.nn.tanh(self.W(encoder_output)))  # (batch, T, 1)
        weights = tf.nn.softmax(score, axis=1)                  # (batch, T, 1)
        context = tf.reduce_sum(weights * encoder_output, axis=1)  # (batch, H)
        return context, tf.squeeze(weights, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.W.units})
        return cfg


# ─── Model builder ────────────────────────────────────────────────────────────

def build_technical_lstm(
    n_features: int,
    lookback: int,
    cfg=None,
) -> Model:
    """
    Build the LSTM model.

    Args:
        n_features : number of input features per timestep
        lookback   : sequence length (days)
        cfg        : TechnicalModelConfig (uses global CFG if None)

    Returns:
        Compiled Keras model
    """
    if cfg is None:
        cfg = CFG.technical

    inp = keras.Input(shape=(lookback, n_features), name="candles")
    x   = inp

    # ── Stacked Bidirectional LSTM ─────────────────────────────────────
    for i, units in enumerate(cfg.lstm_units):
        return_sequences = True  # always True — attention needs all timesteps
        x = layers.Bidirectional(
            layers.LSTM(
                units,
                return_sequences=return_sequences,
                dropout=cfg.dropout,
                recurrent_dropout=cfg.recurrent_dropout,
                kernel_regularizer=keras.regularizers.l2(1e-4),
            ),
            name=f"bilstm_{i}",
        )(x)
        x = layers.LayerNormalization(name=f"ln_{i}")(x)

    # ── Temporal Attention (or GlobalAveragePooling fallback) ──────────
    if cfg.use_attention:
        attn_units = cfg.lstm_units[-1] * 2   # *2 because Bidirectional
        context, attn_weights = TemporalAttention(units=attn_units, name="attention")(x)
    else:
        context = layers.GlobalAveragePooling1D(name="gap")(x)

    # ── Dense head ────────────────────────────────────────────────────
    x = context
    for i, units in enumerate(cfg.dense_units):
        x = layers.Dense(units, name=f"dense_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("gelu", name=f"act_{i}")(x)
        x = layers.Dropout(cfg.dropout, name=f"drop_{i}")(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax", name="proba")(x)

    model = Model(inputs=inp, outputs=out, name="TechnicalLSTM")
    model.compile(
        optimizer=Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_acc")],
    )
    return model


# ─── Training ─────────────────────────────────────────────────────────────────

def train_technical_model(
    splits: Dict[str, np.ndarray],
    class_weights: Dict[int, float],
    n_features: int,
    cfg=None,
    save_dir: Optional[Path] = None,
    ticker: str = "model",
) -> Tuple[Model, dict]:
    """
    Train Model 2 with early stopping and LR scheduling.

    Returns:
        model   : trained Keras model
        history : training history dict
    """
    if cfg is None:
        cfg = CFG.technical
    if save_dir is None:
        save_dir = MODELS_DIR

    model = build_technical_lstm(n_features, cfg.lookback_days, cfg)

    if CFG.verbose:
        model.summary()

    # ── Callbacks ──────────────────────────────────────────────────────
    ckpt_path = str(save_dir / f"{ticker}_technical_best.keras")
    cb_list = [
        callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=cfg.early_stop_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=cfg.lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=str(save_dir / f"logs/{ticker}_technical"),
            histogram_freq=0,
        ),
    ]

    # ── Fit ────────────────────────────────────────────────────────────
    history = model.fit(
        splits["X_train"], splits["y_train"],
        validation_data=(splits["X_val"], splits["y_val"]),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1 if CFG.verbose else 0,
    )

    return model, history.history


# ─── Inference ────────────────────────────────────────────────────────────────

def predict_proba_technical(
    model: Model,
    X: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Run inference and return probability matrix (N, NUM_CLASSES).
    Compatible with meta-model input format.
    """
    return model.predict(X, batch_size=batch_size, verbose=0)


def load_technical_model(
    ticker: str,
    save_dir: Optional[Path] = None,
) -> Model:
    if save_dir is None:
        save_dir = MODELS_DIR
    path = save_dir / f"{ticker}_technical_best.keras"
    return keras.models.load_model(
        path,
        custom_objects={"TemporalAttention": TemporalAttention},
    )


# ─── Out-of-fold predictions (for meta-model training) ────────────────────────

def generate_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    cfg=None,
    n_folds: int = 5,
) -> np.ndarray:
    """
    Time-series cross-validation to generate OOF probabilities.
    Each fold trains on past, predicts on future (no leakage).

    Returns:
        oof_proba : (N, NUM_CLASSES) — predictions aligned with input index
    """
    if cfg is None:
        cfg = CFG.technical

    oof_proba = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    fold_size = len(X) // n_folds

    print(f"[OOF] Generating {n_folds}-fold OOF predictions for meta-model...")
    for fold in range(1, n_folds):
        train_end = fold * fold_size
        val_start = train_end
        val_end   = (fold + 1) * fold_size if fold < n_folds - 1 else len(X)

        X_tr, y_tr = X[:train_end], y[:train_end]
        X_vl       = X[val_start:val_end]

        cw = compute_class_weights_from_array(y_tr)

        # Quick training (fewer epochs for OOF)
        fold_cfg = CFG.technical
        fold_cfg.epochs = 50
        fold_cfg.early_stop_patience = 10

        model = build_technical_lstm(n_features, cfg.lookback_days, fold_cfg)
        splits_fold = {
            "X_train": X_tr, "y_train": y_tr,
            "X_val":   X_vl, "y_val":   y[val_start:val_end],
        }
        model.fit(
            X_tr, y_tr,
            validation_data=(X_vl, y[val_start:val_end]),
            epochs=50,
            batch_size=cfg.batch_size,
            class_weight=cw,
            callbacks=[
                callbacks.EarlyStopping(patience=10, restore_best_weights=True)
            ],
            verbose=0,
        )
        oof_proba[val_start:val_end] = model.predict(X_vl, verbose=0)
        print(f"  Fold {fold}/{n_folds-1} done — val range [{val_start}, {val_end})")
        del model
        tf.keras.backend.clear_session()

    return oof_proba


def compute_class_weights_from_array(y: np.ndarray) -> Dict[int, float]:
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


# ─── Quick sanity check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.pipeline import build_technical_dataset

    data = build_technical_dataset("AAPL", start="2015-01-01")
    sp   = data["splits"]

    model = build_technical_lstm(data["n_features"], CFG.technical.lookback_days)
    print(f"\nModel params: {model.count_params():,}")

    # Single forward pass
    dummy = sp["X_train"][:4]
    out   = model(dummy, training=False)
    print(f"Output shape: {out.shape} | Proba sum: {out.numpy().sum(axis=1)}")
