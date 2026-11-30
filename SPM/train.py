"""
train.py — Master orchestrator: trains all 4 models for a given ticker.

Pipeline:
  Stage 0  Load sector model (pretrained on 20-30 stocks, used as backbone)
  Stage 1  Fundamental model  → P(class | financial report)
  Stage 2  Technical LSTM     → P(class | 60-day OHLCV + indicators)
  Stage 3  News LSTM          → P(class | 30-day headlines)  [optional]
  Stage 4  XGBoost meta-model → final P(class) from OOF stack

Saved artefacts per ticker:
  saved_models/{sector}/sector_model.keras   ← shared sector backbone
  saved_models/fundamental/                  ← shared fundamental model
  saved_models/{TICKER}/technical_best.keras
  saved_models/{TICKER}/technical_scaler.pkl
  saved_models/{TICKER}/news_best.keras      (if --use-news)
  saved_models/{TICKER}/meta.pkl
  saved_models/{TICKER}/results.json

Usage:
  python train.py --ticker AAPL
  python train.py --ticker MSFT --start 2000-01-01
  python train.py --ticker JPM  --skip-fundamental --skip-news
  python train.py --ticker TSLA --force-all          # retrain everything
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.metrics import classification_report, log_loss

import random, tensorflow as tf
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

from config import CFG, NUM_CLASSES, CLASS_LABELS, MODELS_DIR, DATA_DIR
from data.sectors import TICKER_TO_SECTOR, ALL_TICKERS, sector_model_path
from data.pipeline import build_technical_dataset
from models.fundamental import (
    load_fundamental_model, predict_proba_fundamental,
    FUND_MODEL_PATH, FEATURE_COLS, build_features, fetch_quarterly,
    fetch_prices, price_near, FUND_META_PATH,
)
from models.technical_lstm import (
    build_technical_lstm, TemporalAttention,
    train_technical_model, predict_proba_technical,
    generate_oof_predictions, load_technical_model,
)
from models.news_lstm import (
    build_nlp_dataset, train_news_model,
    predict_proba_news, load_news_model,
)
from models.meta_model import (
    MetaModel, assemble_meta_features,
    train_meta_with_kfold, DecisionEngine,
)
from train_sector import load_sector_model


# ─── Per-ticker paths ─────────────────────────────────────────────────────────

def ticker_dir(ticker: str) -> Path:
    d = MODELS_DIR / ticker.upper()
    d.mkdir(parents=True, exist_ok=True)
    return d

def _path(ticker, name): return ticker_dir(ticker) / name


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _print_section(title: str):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


def _evaluate(name, proba, y_true):
    acc = float((proba.argmax(1) == y_true).mean())
    ll  = float(log_loss(y_true, proba, labels=list(range(NUM_CLASSES))))
    print(f"\n  [{name}]  acc={acc:.4f}  log-loss={ll:.4f}")
    print(classification_report(y_true, proba.argmax(1),
                                target_names=CLASS_LABELS, zero_division=0))
    return acc, ll


# ─── Stage 0: Sector backbone ─────────────────────────────────────────────────

def _load_sector_backbone(ticker: str):
    """Load pretrained sector model. Returns None if not available."""
    sector = TICKER_TO_SECTOR.get(ticker.upper())
    if sector is None:
        print(f"  [Sector] '{ticker}' not in sector registry — skipping backbone")
        return None, None, None
    spath = sector_model_path(sector)
    if not spath.exists():
        print(f"  [Sector] No pretrained model for sector '{sector}'.")
        print(f"           Run first: python train_sector.py --sector {sector}")
        return None, None, None
    model, scaler, meta = load_sector_model(sector)
    print(f"  [Sector] Loaded '{sector}' backbone ✓")
    return model, scaler, sector


# ─── Stage 1: Fundamental ─────────────────────────────────────────────────────

def _get_fundamental_proba(
    ticker: str,
    n_samples_needed: int,
) -> Optional[np.ndarray]:
    """
    Return fundamental model probabilities aligned to n_samples_needed.
    Fundamental model operates at quarterly frequency, so we
    forward-fill each quarter's proba to cover all daily windows.
    If model not trained, returns None (meta-model uses uniform prior).
    """
    try:
        if not FUND_MODEL_PATH().exists():
            print("  [Fund] Model not trained — using uniform prior")
            return None

        model, scaler, meta = load_fundamental_model()
        raw    = fetch_quarterly(ticker)
        if raw.empty: return None
        raw    = build_features(raw)

        proba  = predict_proba_fundamental(model, scaler, meta, raw)   # (Q, 5)

        # Repeat last quarter's proba across all technical windows
        # (a simplification — in production you'd align by date)
        repeated = np.tile(proba[-1:], (n_samples_needed, 1))
        return repeated.astype(np.float32)

    except Exception as e:
        print(f"  [Fund] Failed to get proba: {e}")
        return None


# ─── Stage 2: Technical LSTM ─────────────────────────────────────────────────

def _train_or_load_technical(
    ticker: str,
    start: str,
    end: Optional[str],
    sector_model,
    force: bool,
):
    ckpt = _path(ticker, "technical_best.keras")
    scalerp = _path(ticker, "technical_scaler.pkl")

    tech_data = build_technical_dataset(
        ticker=ticker, start=start, end=end,
        scaler_save_path=scalerp,
    )
    sp       = tech_data["splits"]
    n_feats  = tech_data["n_features"]

    if not force and ckpt.exists():
        print(f"  Loading existing technical model: {ckpt.name}")
        model = load_technical_model(ticker, ticker_dir(ticker))
    else:
        import copy
        ft_cfg = copy.deepcopy(CFG.technical)

        # If sector model available: freeze first LSTM layer, transfer weights
        if sector_model is not None:
            ft_cfg.learning_rate     = 1e-4
            ft_cfg.epochs            = 60
            ft_cfg.early_stop_patience = 12

        model, _ = train_technical_model(
            splits=sp,
            class_weights=tech_data["class_weights"],
            n_features=n_feats,
            cfg=ft_cfg,
            save_dir=ticker_dir(ticker),
            ticker=ticker,
        )

        # Transfer sector weights if available
        if sector_model is not None:
            transferred = 0
            for layer in model.layers:
                try:
                    src = sector_model.get_layer(layer.name)
                    layer.set_weights(src.get_weights())
                    transferred += 1
                except (ValueError, AttributeError):
                    pass
            print(f"  [Transfer] {transferred} layers transferred from sector model")

    return model, sp, n_feats, tech_data["scaler"]


# ─── Stage 3: News LSTM ───────────────────────────────────────────────────────

def _train_or_load_news(
    ticker: str,
    y_full: np.ndarray,
    force: bool,
):
    ckpt = _path(ticker, "news_best.keras")
    try:
        date_range = pd.date_range(
            end=pd.Timestamp.today(), periods=len(y_full), freq="B"
        )
        price_labels = pd.Series(y_full.astype(int), index=date_range)
        nlp_data = build_nlp_dataset(
            ticker=ticker,
            price_dates=date_range,
            price_labels=price_labels,
        )
        nsp = nlp_data["splits"]

        if not force and ckpt.exists():
            news_model = load_news_model(ticker, ticker_dir(ticker))
        else:
            news_model, _ = train_news_model(
                X_train=nsp["X_train"], y_train=nsp["y_train"],
                X_val=nsp["X_val"],   y_val=nsp["y_val"],
                class_weights=nlp_data["class_weights"],
                ticker=ticker,
                save_dir=ticker_dir(ticker),
            )

        news_test  = predict_proba_news(news_model, nsp["X_test"])
        news_oof   = predict_proba_news(
            news_model,
            np.concatenate([nsp["X_train"], nsp["X_val"]])
        )
        return news_model, news_oof, news_test, nsp

    except Exception as e:
        print(f"  [News] Failed ({e}) — using uniform prior")
        return None, None, None, None


# ─── Main pipeline ────────────────────────────────────────────────────────────

def train_ticker(
    ticker:             str,
    start:              str  = "2000-01-01",
    end:                Optional[str] = None,
    skip_fundamental:   bool = False,
    skip_news:          bool = False,
    force_all:          bool = False,
) -> dict:

    ticker = ticker.upper()
    print(f"\n{'#'*55}")
    print(f"  TRAINING PIPELINE — {ticker}")
    print(f"  Period : {start} → {end or 'today'}")
    print(f"{'#'*55}")

    # ── Stage 0: sector backbone ─────────────────────────────────────
    _print_section("Stage 0 — Sector backbone")
    sector_model, sector_scaler, sector_name = _load_sector_backbone(ticker)

    # ── Stage 2: Technical LSTM ───────────────────────────────────────
    _print_section("Stage 2 — Technical LSTM")
    tech_model, sp, n_feats, tech_scaler = _train_or_load_technical(
        ticker, start, end, sector_model, force=force_all
    )
    X_full = np.concatenate([sp["X_train"], sp["X_val"]])
    y_full = np.concatenate([sp["y_train"], sp["y_val"]])

    print(f"\n  Generating OOF technical probas...")
    tech_oof = generate_oof_predictions(
        X_full, y_full, n_feats, n_folds=CFG.meta.n_folds
    )
    tech_test = predict_proba_technical(tech_model, sp["X_test"])

    _evaluate("Technical (test)", tech_test, sp["y_test"])

    # ── Stage 1: Fundamental ──────────────────────────────────────────
    _print_section("Stage 1 — Fundamental model")
    if skip_fundamental:
        print("  Skipped — using uniform prior")
        fund_oof  = np.full((len(tech_oof),     NUM_CLASSES), 1./NUM_CLASSES, "float32")
        fund_test = np.full((len(sp["X_test"]), NUM_CLASSES), 1./NUM_CLASSES, "float32")
    else:
        fund_oof  = _get_fundamental_proba(ticker, len(tech_oof))
        fund_test = _get_fundamental_proba(ticker, len(sp["X_test"]))
        if fund_oof is None:
            fund_oof  = np.full((len(tech_oof),     NUM_CLASSES), 1./NUM_CLASSES, "float32")
            fund_test = np.full((len(sp["X_test"]), NUM_CLASSES), 1./NUM_CLASSES, "float32")
        else:
            print(f"  Fundamental probas loaded ✓  shape={fund_oof.shape}")

    # ── Stage 3: News LSTM ────────────────────────────────────────────
    _print_section("Stage 3 — News LSTM")
    if skip_news:
        print("  Skipped — using uniform prior")
        news_oof = news_test = None
    else:
        _, news_oof, news_test, nsp = _train_or_load_news(
            ticker, y_full, force=force_all
        )

    if news_oof is None:
        news_oof  = np.full((len(tech_oof),     NUM_CLASSES), 1./NUM_CLASSES, "float32")
        news_test = np.full((len(sp["X_test"]), NUM_CLASSES), 1./NUM_CLASSES, "float32")

    # Align lengths (news windows may differ from technical)
    min_n = min(len(tech_oof), len(news_oof), len(fund_oof))
    tech_oof  = tech_oof[-min_n:]
    news_oof  = news_oof[-min_n:]
    fund_oof  = fund_oof[-min_n:]
    y_meta    = y_full[-min_n:]

    # ── Stage 4: XGBoost meta-model ──────────────────────────────────
    _print_section("Stage 4 — XGBoost meta-model")
    X_meta_train = assemble_meta_features(tech_oof,  news_oof,  fund_oof)
    X_meta_test  = assemble_meta_features(tech_test, news_test, fund_test)
    print(f"  Meta features: {X_meta_train.shape}")

    meta_model, _, cv = train_meta_with_kfold(X_meta_train, y_meta)
    meta_model.save(path=_path(ticker, "meta.pkl"))

    # ── Final evaluation ──────────────────────────────────────────────
    _print_section("Final ensemble — test set")
    y_test     = sp["y_test"][-len(X_meta_test):]
    final_prob = meta_model.predict_proba(X_meta_test)
    acc, ll    = _evaluate("Ensemble", final_prob, y_test)

    engine    = DecisionEngine()
    decisions = engine.decide_batch(final_prob[:5])
    print("\n  Sample decisions:")
    for d in decisions:
        prob_str = "  ".join(f"{k}:{v:.2f}" for k, v in d["proba"].items())
        print(f"    {d['signal']:10s} conf={d['confidence']:.3f}  [{prob_str}]")

    # ── Save results ──────────────────────────────────────────────────
    results = {
        "ticker":               ticker,
        "sector":               sector_name,
        "start":                start,
        "end":                  end or "today",
        "test_accuracy":        round(acc,  4),
        "test_log_loss":        round(ll,   4),
        "meta_cv_accuracy":     round(float(np.mean(cv["accuracy"])), 4),
        "meta_cv_accuracy_std": round(float(np.std(cv["accuracy"])),  4),
        "n_features_technical": n_feats,
        "meta_feature_dim":     X_meta_train.shape[1],
        "used_fundamental":     not skip_fundamental,
        "used_news":            not skip_news,
        "model_dir":            str(ticker_dir(ticker)),
    }
    with open(_path(ticker, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Done] {ticker} — results saved → {ticker_dir(ticker)}/results.json")
    return results


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train full ensemble for a ticker",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--ticker",             required=True,       help="e.g. AAPL")
    parser.add_argument("--start",              default="2000-01-01")
    parser.add_argument("--end",                default=None)
    parser.add_argument("--skip-fundamental",   action="store_true",
                        help="Skip fundamental model (use uniform prior)")
    parser.add_argument("--skip-news",          action="store_true",
                        help="Skip news LSTM (use uniform prior)")
    parser.add_argument("--force-all",          action="store_true",
                        help="Retrain even if weights already exist")
    args = parser.parse_args()

    train_ticker(
        ticker           = args.ticker,
        start            = args.start,
        end              = args.end,
        skip_fundamental = args.skip_fundamental,
        skip_news        = args.skip_news,
        force_all        = args.force_all,
    )
