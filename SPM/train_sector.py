"""
train_sector.py — Train one LSTM model per sector, save to saved_models/{sector}/.

Directory layout after training:
  saved_models/
  ├── tech/
  │   ├── sector_model.keras
  │   ├── sector_scaler.pkl
  │   ├── sector_meta.pkl
  │   └── results.json
  ├── finance/ ...
  ├── healthcare/ ...
  ├── energy/ ...
  └── consumer/ ...

Usage:
  python train_sector.py --sector tech
  python train_sector.py --all
  python train_sector.py --sector tech --debug        # 3 tickers, 30 epochs
  python train_sector.py --all --skip-if-exists       # skip already trained
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, copy, json, time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib

import random, tensorflow as tf
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

from tensorflow import keras
from tensorflow.keras import callbacks as cb
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, log_loss
from sklearn.utils.class_weight import compute_class_weight

from config import CFG, NUM_CLASSES, MODELS_DIR
from data.sectors import (
    SECTORS, build_sector_dataset, SectorDataset,
    sector_model_dir, sector_model_path, sector_scaler_path,
    sector_meta_path, sector_results_path,
)
from models.technical_lstm import (
    build_technical_lstm, TemporalAttention,
    predict_proba_technical, generate_oof_predictions,
    compute_class_weights_from_array,
)
from models.meta_model import (
    MetaModel, assemble_meta_features, train_meta_with_kfold,
)

CLASS_LABELS = ["flat", "+5%", "+10%", "+15%", "+20%+"]


# ─── Scaling ──────────────────────────────────────────────────────────────────

def scale_sector_splits(
    splits: Dict[str, np.ndarray],
    sector: str,
) -> Tuple[Dict, RobustScaler]:
    X_tr = splits["X_train"]
    _, T, F = X_tr.shape
    scaler = RobustScaler()
    scaler.fit(X_tr.reshape(-1, F))
    def _t(X):
        s = X.shape
        return scaler.transform(X.reshape(-1, s[2])).reshape(s)
    scaled = dict(splits)
    for k in ("X_train", "X_val", "X_test"):
        scaled[k] = _t(splits[k])
    joblib.dump(scaler, sector_scaler_path(sector))
    return scaled, scaler


# ─── Stage 1: LSTM ───────────────────────────────────────────────────────────

def train_sector_lstm(
    sector: str,
    splits: Dict[str, np.ndarray],
    n_features: int,
    debug: bool = False,
) -> keras.Model:
    cfg = copy.deepcopy(CFG.technical)
    if debug:
        cfg.lstm_units = [64, 32]; cfg.dense_units = [32]
        cfg.epochs = 30; cfg.early_stop_patience = 8
        cfg.batch_size = 256; cfg.learning_rate = 5e-4
    else:
        cfg.lstm_units = [128, 64]; cfg.dense_units = [64, 32]
        cfg.epochs = 100; cfg.early_stop_patience = 18
        cfg.batch_size = 128; cfg.learning_rate = 5e-4

    model = build_technical_lstm(n_features, cfg.lookback_days, cfg)
    model.compile(
        optimizer=Adam(cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2")],
    )
    print(f"  Model params: {model.count_params():,}")

    # Combine recency weights x class weights
    cw = compute_class_weights_from_array(splits["y_train"])
    sw = splits["w_train"].copy()
    for i, yi in enumerate(splits["y_train"]):
        sw[i] *= cw[int(yi)]
    sw /= sw.mean()

    ckpt = str(sector_model_path(sector))
    cb_list = [
        cb.ModelCheckpoint(ckpt, monitor="val_accuracy",
                           save_best_only=True, verbose=1),
        cb.EarlyStopping(monitor="val_accuracy",
                         patience=cfg.early_stop_patience,
                         restore_best_weights=True, verbose=1),
        cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                             patience=8, min_lr=1e-6, verbose=1),
        cb.TensorBoard(log_dir=str(MODELS_DIR / sector / "logs"),
                       histogram_freq=0),
    ]

    model.fit(
        splits["X_train"], splits["y_train"],
        validation_data=(splits["X_val"], splits["y_val"]),
        sample_weight=sw,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=cb_list,
        verbose=1,
    )
    return model


# ─── Stage 2: XGBoost meta ───────────────────────────────────────────────────

def train_sector_meta(
    sector: str,
    model: keras.Model,
    splits: Dict[str, np.ndarray],
) -> MetaModel:
    X_full = np.concatenate([splits["X_train"], splits["X_val"]])
    y_full = np.concatenate([splits["y_train"], splits["y_val"]])
    n_feats = X_full.shape[2]

    print(f"\n  [Meta] OOF predictions on {len(X_full):,} samples...")
    tech_oof = generate_oof_predictions(X_full, y_full, n_feats,
                                        n_folds=CFG.meta.n_folds)
    news_oof = np.full((len(tech_oof), NUM_CLASSES), 1.0 / NUM_CLASSES, "float32")
    X_meta   = assemble_meta_features(tech_oof, news_oof)

    print(f"  [Meta] Training XGBoost on {X_meta.shape}...")
    meta, _, cv = train_meta_with_kfold(X_meta, y_full)
    meta.save(path=sector_meta_path(sector))
    print(f"  [Meta] CV acc: {np.mean(cv['accuracy']):.4f} "
          f"(+/-{np.std(cv['accuracy']):.4f})")
    return meta


# ─── Stage 3: Eval + save ────────────────────────────────────────────────────

def evaluate_and_save(
    sector: str,
    model: keras.Model,
    meta: MetaModel,
    splits: Dict,
    ds: SectorDataset,
    elapsed_min: float,
) -> Dict:
    tech_p = predict_proba_technical(model, splits["X_test"])
    news_p = np.full((len(splits["X_test"]), NUM_CLASSES), 1.0 / NUM_CLASSES, "float32")
    final  = meta.predict_proba(assemble_meta_features(tech_p, news_p))
    y_pred = final.argmax(1)
    y_test = splits["y_test"]

    acc = float((y_pred == y_test).mean())
    ll  = float(log_loss(y_test, final, labels=list(range(NUM_CLASSES))))

    print(f"\n{'='*55}")
    print(f"  RESULTS — {sector.upper()}")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred,
                                target_names=CLASS_LABELS, zero_division=0))
    print(f"  Log-loss : {ll:.4f}  |  Accuracy : {acc:.4f}  |  Time: {elapsed_min:.1f}min")

    # Count actual tickers used
    n_tickers = len(set(ds.tickers))

    results = {
        "sector":           sector,
        "tickers":          SECTORS[sector],
        "n_tickers_used":   n_tickers,
        "total_windows":    int(len(ds.X)),
        "train_windows":    int(len(splits["X_train"])),
        "val_windows":      int(len(splits["X_val"])),
        "test_windows":     int(len(splits["X_test"])),
        "n_features":       int(ds.n_features),
        "test_accuracy":    round(acc, 4),
        "test_log_loss":    round(ll, 4),
        "class_distribution": {int(k): int(v) for k, v in ds.class_distribution.items()},
        "training_minutes": round(elapsed_min, 1),
        "model_path":       str(sector_model_path(sector)),
        "scaler_path":      str(sector_scaler_path(sector)),
        "meta_path":        str(sector_meta_path(sector)),
    }
    with open(sector_results_path(sector), "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results → {sector_results_path(sector)}")
    return results


# ─── Master pipeline ─────────────────────────────────────────────────────────

def train_sector(
    sector: str,
    start:          str  = "2000-01-01",
    end:            Optional[str] = None,
    skip_if_exists: bool = False,
    debug:          bool = False,
) -> Dict:
    """
    Full training pipeline for one sector.

    Args:
        sector          : "tech" | "finance" | "healthcare" | "energy" | "consumer"
        start           : earliest date (default 2000-01-01)
        end             : latest date (None = today)
        skip_if_exists  : skip if saved_models/{sector}/sector_model.keras exists
        debug           : fast smoke-test (3 tickers, 30 epochs)
    """
    sector = sector.lower()
    if sector not in SECTORS:
        raise ValueError(f"Unknown sector '{sector}'. Options: {list(SECTORS)}")

    if skip_if_exists and sector_model_path(sector).exists():
        print(f"[{sector.upper()}] Already trained — skipping.")
        rp = sector_results_path(sector)
        return json.load(open(rp)) if rp.exists() else {"sector": sector, "status": "skipped"}

    print(f"\n{'#'*60}")
    print(f"  TRAINING: {sector.upper()}")
    print(f"  Period  : {start} to {end or 'today'}")
    print(f"  Tickers : {len(SECTORS[sector])} registered")
    if debug: print("  MODE    : DEBUG (3 tickers, 30 epochs)")
    print(f"{'#'*60}")

    t0 = time.time()

    # debug: use only 3 tickers
    if debug:
        original = SECTORS[sector][:]
        SECTORS[sector] = original[:3]

    ds = build_sector_dataset(sector, start=start, end=end)

    if debug:
        SECTORS[sector] = original

    splits = ds.split()
    print(f"\n  Train {splits['X_train'].shape} | "
          f"Val {splits['X_val'].shape} | "
          f"Test {splits['X_test'].shape}")

    splits, scaler = scale_sector_splits(splits, sector)

    print(f"\n  [Stage 1] Training LSTM...")
    model = train_sector_lstm(sector, splits, ds.n_features, debug=debug)

    print(f"\n  [Stage 2] Training XGBoost meta...")
    meta = train_sector_meta(sector, model, splits)

    results = evaluate_and_save(
        sector, model, meta, splits, ds, (time.time() - t0) / 60
    )
    tf.keras.backend.clear_session()
    return results


def train_all_sectors(
    start:          str  = "2000-01-01",
    skip_if_exists: bool = False,
    debug:          bool = False,
) -> pd.DataFrame:
    all_results = []
    for sector in SECTORS:
        try:
            r = train_sector(sector, start=start,
                             skip_if_exists=skip_if_exists, debug=debug)
            all_results.append(r)
        except Exception as e:
            print(f"\n[ERROR] {sector}: {e}")
            all_results.append({"sector": sector, "error": str(e)})
        tf.keras.backend.clear_session()

    df = pd.DataFrame(all_results).set_index("sector")
    cols = ["test_accuracy", "test_log_loss", "total_windows",
            "n_tickers_used", "training_minutes"]
    print(f"\n{'='*60}\n  ALL SECTORS SUMMARY\n{'='*60}")
    print(df[[c for c in cols if c in df.columns]].to_string())
    return df


def load_sector_model(sector: str):
    """Load trained sector model + scaler + meta for inference."""
    sector = sector.lower()
    mp = sector_model_path(sector)
    if not mp.exists():
        raise FileNotFoundError(
            f"No model for sector '{sector}'.\n"
            f"Run: python train_sector.py --sector {sector}"
        )
    model  = keras.models.load_model(
        mp, custom_objects={"TemporalAttention": TemporalAttention}
    )
    scaler = joblib.load(sector_scaler_path(sector))
    meta   = MetaModel()
    meta.load(path=sector_meta_path(sector))
    return model, scaler, meta


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sector LSTM models")
    parser.add_argument("--sector", type=str,
                        choices=list(SECTORS) + ["all"],
                        help="Sector name, or 'all'")
    parser.add_argument("--all", dest="all_sectors", action="store_true",
                        help="Train all 5 sectors")
    parser.add_argument("--start",          type=str,  default="2000-01-01")
    parser.add_argument("--end",            type=str,  default=None)
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--debug",          action="store_true",
                        help="Quick test: 3 tickers, 30 epochs")
    args = parser.parse_args()

    if args.all_sectors or args.sector == "all":
        train_all_sectors(args.start,
                          skip_if_exists=args.skip_if_exists,
                          debug=args.debug)
    elif args.sector:
        train_sector(args.sector, start=args.start, end=args.end,
                     skip_if_exists=args.skip_if_exists, debug=args.debug)
    else:
        parser.print_help()
