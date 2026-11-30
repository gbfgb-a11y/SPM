"""
inference.py — Live inference across all 4 models for any trained ticker.

Usage:
  python inference.py --ticker AAPL
  python inference.py --ticker AAPL MSFT NVDA
  python inference.py --ticker AAPL --verbose       # per-model probas
  python inference.py --ticker AAPL --no-fundamental --no-news
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Optional

from config import CFG, NUM_CLASSES, CLASS_LABELS, MODELS_DIR, DATA_DIR
from data.sectors import TICKER_TO_SECTOR
from data.pipeline import download_ohlcv, download_market_context, compute_features
from models.fundamental import (
    load_fundamental_model, build_features, fetch_quarterly,
    fetch_prices, price_near, predict_proba_fundamental,
    FUND_MODEL_PATH,
)
from models.technical_lstm import (
    load_technical_model, predict_proba_technical, TemporalAttention,
)
from models.news_lstm import NewsFetcher, NewsEncoder, load_news_model, predict_proba_news
from models.meta_model import MetaModel, assemble_meta_features, DecisionEngine


# ─── Per-ticker paths ─────────────────────────────────────────────────────────

def _tdir(ticker): return MODELS_DIR / ticker.upper()
def _p(ticker, name): return _tdir(ticker) / name


# ─── Individual model loaders ─────────────────────────────────────────────────

def _load_technical(ticker: str):
    ckpt = _p(ticker, "technical_best.keras")
    scalerp = _p(ticker, "technical_scaler.pkl")
    if not ckpt.exists():
        raise FileNotFoundError(
            f"No technical model for {ticker}. Run: python train.py --ticker {ticker}"
        )
    model  = load_technical_model(ticker, _tdir(ticker))
    scaler = joblib.load(scalerp)
    return model, scaler


def _load_meta(ticker: str) -> MetaModel:
    mp = _p(ticker, "meta.pkl")
    if not mp.exists():
        raise FileNotFoundError(
            f"No meta-model for {ticker}. Run: python train.py --ticker {ticker}"
        )
    m = MetaModel()
    m.load(path=mp)
    return m


# ─── Feature builders ─────────────────────────────────────────────────────────

def _technical_features(ticker: str, scaler) -> np.ndarray:
    """Return scaled (1, lookback, n_features) array using latest OHLCV."""
    lookback = CFG.technical.lookback_days
    df  = download_ohlcv(ticker, start="2018-01-01", cache=False)
    ctx = download_market_context(start="2018-01-01")
    features = compute_features(df, ctx, CFG.technical).dropna()
    if len(features) < lookback:
        raise ValueError(f"Not enough history for {ticker}: {len(features)} < {lookback}")
    window = features.values[-lookback:].astype("float32")
    F = window.shape[1]
    col_means = np.nanmean(window, axis=0)
    inds = np.where(np.isnan(window))
    window[inds] = np.take(col_means, inds[1])
    scaled = scaler.transform(window.reshape(-1, F)).reshape(1, lookback, F)
    return scaled


def _fundamental_features(ticker: str) -> Optional[np.ndarray]:
    """Return (1, 5) fundamental model proba, or None if unavailable."""
    if not FUND_MODEL_PATH().exists():
        return None
    try:
        model, scaler, meta = load_fundamental_model()
        raw  = fetch_quarterly(ticker)
        if raw.empty: return None
        raw  = build_features(raw)
        p    = predict_proba_fundamental(model, scaler, meta, raw.iloc[[-1]])
        return p.astype("float32")   # (1, 5)
    except Exception as e:
        print(f"  [Fund] {ticker}: {e}")
        return None


def _news_features(ticker: str) -> Optional[np.ndarray]:
    """Return (1, lookback, embedding_dim) or None if model not available."""
    ckpt = _p(ticker, "news_best.keras")
    if not ckpt.exists():
        return None
    try:
        lookback = CFG.nlp.news_lookback_days
        fetcher  = NewsFetcher(DATA_DIR)
        encoder  = NewsEncoder(CFG.nlp)
        raw      = fetcher.fetch_headlines(ticker, start="2024-01-01",
                                           max_per_day=CFG.nlp.max_articles_per_day)
        today    = pd.Timestamp.today().normalize()
        dates    = pd.date_range(end=today, periods=lookback, freq="B")
        daily    = fetcher.build_daily_series(raw, dates)
        emb      = encoder.encode_series(daily)          # (lookback, 384)
        return emb.reshape(1, lookback, -1)
    except Exception as e:
        print(f"  [News] {ticker}: {e}")
        return None


# ─── Main predictor ───────────────────────────────────────────────────────────

class EnsemblePredictor:
    """Load all trained models for a ticker and run live inference."""

    def __init__(self, ticker: str, use_fundamental: bool = True, use_news: bool = True):
        self.ticker          = ticker.upper()
        self.use_fundamental = use_fundamental
        self.use_news        = use_news

        print(f"\n[Predictor] Loading {self.ticker}...")
        self.tech_model, self.tech_scaler = _load_technical(self.ticker)
        self.meta_model = _load_meta(self.ticker)
        self.engine     = DecisionEngine()

        self.news_model = None
        if use_news:
            try:
                self.news_model = load_news_model(self.ticker, _tdir(self.ticker))
                print("  ✓ News LSTM loaded")
            except Exception:
                print("  ⚠ No news model — using uniform prior")

        print(f"  ✓ Technical LSTM + meta loaded")

    def predict(self, return_all_probas: bool = False) -> Dict:
        # Technical
        X_tech      = _technical_features(self.ticker, self.tech_scaler)
        tech_proba  = predict_proba_technical(self.tech_model, X_tech)  # (1,5)

        # Fundamental
        if self.use_fundamental:
            fund_proba = _fundamental_features(self.ticker)
        else:
            fund_proba = None
        if fund_proba is None:
            fund_proba = np.full((1, NUM_CLASSES), 1./NUM_CLASSES, "float32")

        # News
        if self.use_news and self.news_model is not None:
            X_news     = _news_features(self.ticker)
            news_proba = (predict_proba_news(self.news_model, X_news)
                          if X_news is not None
                          else np.full((1, NUM_CLASSES), 1./NUM_CLASSES, "float32"))
        else:
            news_proba = np.full((1, NUM_CLASSES), 1./NUM_CLASSES, "float32")

        # Meta
        X_meta      = assemble_meta_features(tech_proba, news_proba, fund_proba)
        final_proba = self.meta_model.predict_proba(X_meta)   # (1,5)

        decision = self.engine.decide(final_proba[0])
        decision["ticker"] = self.ticker

        if return_all_probas:
            decision["model_probas"] = {
                "fundamental": fund_proba[0].tolist(),
                "technical":   tech_proba[0].tolist(),
                "news":        news_proba[0].tolist(),
                "ensemble":    final_proba[0].tolist(),
            }
        return decision


# ─── Pretty print ─────────────────────────────────────────────────────────────

def print_prediction(pred: Dict):
    signal = pred.get("signal", "?")
    conf   = pred.get("confidence", 0)
    ticker = pred.get("ticker", "")
    proba  = pred.get("proba", {})
    emoji  = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal, "⚪")

    print(f"\n{'─'*52}")
    print(f"  {emoji}  {ticker}  →  {signal}  (conf: {conf:.1%})")
    print(f"{'─'*52}")
    for label, p in proba.items():
        bar = "█" * int(p * 32)
        print(f"  {label:12s}  {bar:<32s}  {p:.1%}")

    if "model_probas" in pred:
        print(f"\n  Per-model breakdown:")
        for name, pvec in pred["model_probas"].items():
            vals = "  ".join(f"{CLASS_LABELS[i]}:{v:.2f}" for i, v in enumerate(pvec))
            print(f"    {name:<13s}: {vals}")
    print()


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ensemble stock predictor — inference")
    parser.add_argument("--ticker",          nargs="+", required=True)
    parser.add_argument("--verbose",         action="store_true")
    parser.add_argument("--no-fundamental",  action="store_true")
    parser.add_argument("--no-news",         action="store_true")
    args = parser.parse_args()

    for ticker in args.ticker:
        try:
            predictor = EnsemblePredictor(
                ticker,
                use_fundamental=not args.no_fundamental,
                use_news=not args.no_news,
            )
            result = predictor.predict(return_all_probas=args.verbose)
            print_prediction(result)
        except FileNotFoundError as e:
            print(f"\n[Error] {ticker}: {e}")
        except Exception as e:
            print(f"\n[Error] {ticker}: {e}")
