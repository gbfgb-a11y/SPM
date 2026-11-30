"""
models/meta_model.py — Model 4: XGBoost / LightGBM stacking ensemble.

Takes as input the concatenated probability vectors from Models 1, 2, 3
and learns to combine them into a final prediction.

Key design:
  • Input features = [M1_p0..p4, M2_p0..p4, M3_p0..p4] + optional extras
    → 15-dimensional feature vector (3 models × 5 classes)
  • Trained on out-of-fold predictions to avoid leakage
  • Outputs P(class=k) for k ∈ {0,1,2,3,4}
  • Also supports predict_signal() → {"buy", "hold", "sell"} + confidence
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib

from config import CFG, NUM_CLASSES, MODELS_DIR


# ─── Meta-feature assembler ───────────────────────────────────────────────────

def assemble_meta_features(
    proba_technical: np.ndarray,            # (N, 5)
    proba_news: np.ndarray,                 # (N, 5)
    proba_fundamental: Optional[np.ndarray] = None,  # (N, 5) or None
    extra_features: Optional[np.ndarray] = None,     # (N, K) optional extras
) -> np.ndarray:
    """
    Concatenate all model outputs into a flat feature vector per sample.

    Feature layout:
      [tech_p0..p4 | news_p0..p4 | (fund_p0..p4) | (extras)]

    Also adds:
      • Entropy of each model's distribution (uncertainty signal)
      • Argmax class of each model (discrete prediction)
      • Weighted consensus: mean proba across models
    """
    parts = [proba_technical, proba_news]

    if proba_fundamental is not None:
        parts.append(proba_fundamental)

    # Entropy of each model's distribution → higher entropy = less confident
    for p in parts:
        ent = -np.sum(p * np.log(p + 1e-9), axis=1, keepdims=True)
        parts.append(ent)

    # Argmax (discrete prediction) for each model
    for i in range(len([proba_technical, proba_news]) + (1 if proba_fundamental is not None else 0)):
        am = np.argmax(parts[i], axis=1, keepdims=True) / (NUM_CLASSES - 1)  # normalised
        parts.append(am)

    # Mean proba across available models (consensus)
    base_probas = [proba_technical, proba_news]
    if proba_fundamental is not None:
        base_probas.append(proba_fundamental)
    consensus = np.mean(np.stack(base_probas, axis=0), axis=0)  # (N, 5)
    parts.append(consensus)

    if extra_features is not None:
        parts.append(extra_features)

    return np.concatenate(parts, axis=1).astype(np.float32)


# ─── Meta-model ───────────────────────────────────────────────────────────────

class MetaModel:
    """
    XGBoost or LightGBM stacking ensemble trained on OOF predictions.

    Usage:
        meta = MetaModel()
        meta.fit(X_meta_train, y_train)
        proba = meta.predict_proba(X_meta_test)
    """

    def __init__(self, cfg=None):
        if cfg is None:
            cfg = CFG.meta
        self.cfg = cfg
        self.model = None
        self._build()

    def _build(self):
        if self.cfg.model_type == "xgboost":
            from xgboost import XGBClassifier
            self.model = XGBClassifier(**self.cfg.xgb_params)
        elif self.cfg.model_type == "lightgbm":
            from lightgbm import LGBMClassifier
            self.model = LGBMClassifier(**self.cfg.lgb_params)
        else:
            raise ValueError(f"Unknown meta model type: {self.cfg.model_type}")

    def fit(
        self,
        X_meta: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "MetaModel":
        """Train the meta-model."""
        fit_kwargs: Dict = {}

        if X_val is not None and y_val is not None:
            if self.cfg.model_type == "xgboost":
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                fit_kwargs["early_stopping_rounds"] = 50
                fit_kwargs["verbose"] = 50 if CFG.verbose else False
            elif self.cfg.model_type == "lightgbm":
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                fit_kwargs["callbacks"] = [
                    __import__("lightgbm").early_stopping(50, verbose=CFG.verbose)
                ]

        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight

        self.model.fit(X_meta, y, **fit_kwargs)
        return self

    def predict_proba(self, X_meta: np.ndarray) -> np.ndarray:
        """Returns (N, NUM_CLASSES) probability matrix."""
        proba = self.model.predict_proba(X_meta)
        # Some implementations return (N, n_classes) — ensure shape is correct
        assert proba.shape[1] == NUM_CLASSES, f"Expected {NUM_CLASSES} classes, got {proba.shape[1]}"
        return proba.astype(np.float32)

    def predict(self, X_meta: np.ndarray) -> np.ndarray:
        return self.model.predict(X_meta)

    def feature_importance(self, feature_names: Optional[List[str]] = None) -> pd.Series:
        """Return feature importances as a sorted Series."""
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
        else:
            raise AttributeError("Model has no feature_importances_")
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(len(imp))]
        return pd.Series(imp, index=feature_names).sort_values(ascending=False)

    def save(self, path: Optional[Path] = None, ticker: str = "model"):
        if path is None:
            path = MODELS_DIR / f"{ticker}_meta.pkl"
        joblib.dump(self.model, path)
        print(f"[Meta] Saved to {path}")

    def load(self, path: Optional[Path] = None, ticker: str = "model"):
        if path is None:
            path = MODELS_DIR / f"{ticker}_meta.pkl"
        self.model = joblib.load(path)
        return self


# ─── K-Fold cross-val on meta features ───────────────────────────────────────

def train_meta_with_kfold(
    X_meta: np.ndarray,
    y: np.ndarray,
    cfg=None,
) -> Tuple[MetaModel, np.ndarray, Dict]:
    """
    Train meta-model using k-fold CV on the already-OOF meta features.
    Returns:
        best_model   : MetaModel trained on full data
        oof_proba    : OOF probability predictions
        cv_metrics   : per-fold accuracy / log-loss
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import log_loss, accuracy_score
    if cfg is None:
        cfg = CFG.meta

    kf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=False)
    oof_proba  = np.zeros((len(X_meta), NUM_CLASSES), dtype=np.float32)
    cv_metrics = {"accuracy": [], "log_loss": []}

    print(f"[Meta] {cfg.n_folds}-fold CV on meta features...")
    for fold, (tr_idx, vl_idx) in enumerate(kf.split(X_meta, y)):
        meta = MetaModel(cfg)
        meta.fit(
            X_meta[tr_idx], y[tr_idx],
            X_meta[vl_idx], y[vl_idx],
        )
        p = meta.predict_proba(X_meta[vl_idx])
        oof_proba[vl_idx] = p
        acc = accuracy_score(y[vl_idx], p.argmax(axis=1))
        ll  = log_loss(y[vl_idx], p)
        cv_metrics["accuracy"].append(acc)
        cv_metrics["log_loss"].append(ll)
        print(f"  Fold {fold+1}/{cfg.n_folds} — acc: {acc:.4f} | log-loss: {ll:.4f}")

    print(f"[Meta] Mean acc: {np.mean(cv_metrics['accuracy']):.4f} ± "
          f"{np.std(cv_metrics['accuracy']):.4f}")

    # Train final model on full set
    final_meta = MetaModel(cfg)
    final_meta.fit(X_meta, y)

    return final_meta, oof_proba, cv_metrics


# ─── Decision engine ─────────────────────────────────────────────────────────

class DecisionEngine:
    """
    Converts meta-model probability output into actionable signals.

    Signal logic (configurable thresholds):
      BUY  → P(≥+10%) > buy_threshold and P(flat/down) < bear_threshold
      SELL → P(flat/down) > sell_threshold
      HOLD → otherwise
    """

    def __init__(
        self,
        buy_threshold: float = 0.40,   # P(+10%+) to trigger buy
        bear_threshold: float = 0.45,  # P(class=0) above this → don't buy
        sell_threshold: float = 0.55,  # P(class=0) above this → sell
        min_upside_class: int = 2,     # class index for +10% (depends on TARGET_CLASSES)
    ):
        self.buy_threshold   = buy_threshold
        self.bear_threshold  = bear_threshold
        self.sell_threshold  = sell_threshold
        self.min_upside_class = min_upside_class

    def decide(self, proba: np.ndarray) -> Dict:
        """
        Args:
            proba: (NUM_CLASSES,) probability vector for one sample

        Returns dict with:
            signal     : "BUY" | "HOLD" | "SELL"
            confidence : probability of predicted direction
            expected_upside_class : most likely upside class
            proba_dict : full probability breakdown
        """
        assert len(proba) == NUM_CLASSES

        p_flat   = proba[0]
        p_upside = proba[self.min_upside_class:].sum()
        best_cls = int(proba.argmax())

        proba_dict = {f"+{c}%" if c > 0 else "flat/down": float(p)
                      for c, p in zip([0, 5, 10, 15, 20], proba)}

        if p_upside >= self.buy_threshold and p_flat < self.bear_threshold:
            signal = "BUY"
            confidence = float(p_upside)
        elif p_flat >= self.sell_threshold:
            signal = "SELL"
            confidence = float(p_flat)
        else:
            signal = "HOLD"
            confidence = float(max(p_flat, p_upside))

        return {
            "signal":     signal,
            "confidence": round(confidence, 4),
            "expected_class": best_cls,
            "proba":      proba_dict,
        }

    def decide_batch(self, proba_matrix: np.ndarray) -> List[Dict]:
        return [self.decide(proba_matrix[i]) for i in range(len(proba_matrix))]


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)
    N = 500

    # Simulate OOF probas from 3 models
    def rand_proba(n):
        p = np.random.dirichlet(np.ones(NUM_CLASSES), size=n)
        return p.astype(np.float32)

    tech = rand_proba(N)
    news = rand_proba(N)
    fund = rand_proba(N)
    y    = np.random.randint(0, NUM_CLASSES, N)

    X_meta = assemble_meta_features(tech, news, fund)
    print(f"Meta feature shape: {X_meta.shape}")

    meta, oof, metrics = train_meta_with_kfold(X_meta, y)

    engine = DecisionEngine()
    decisions = engine.decide_batch(oof[:5])
    for d in decisions:
        print(d)
