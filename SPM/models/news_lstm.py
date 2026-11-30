"""
models/news_lstm.py — Model 3: News sentiment LSTM.

Pipeline:
  1. Fetch headlines for ticker (Yahoo Finance RSS / NewsAPI)
  2. Encode each headline with SentenceTransformer (all-MiniLM-L6-v2)
     → 384-dim dense embedding per article
  3. Aggregate per day: mean pooling of article embeddings
  4. Build (lookback_days, embedding_dim) windows → LSTM
  5. Output: softmax over NUM_CLASSES

Design decisions:
  • SentenceTransformer chosen over FinBERT for speed + generality.
    Swap encoder to "finbert" in NLPModelConfig for domain-specific embeddings.
  • Daily mean-pool is simple but effective; can be extended to weighted
    pooling by recency or article importance.
  • On days with no news → zero vector (model learns "silence" signal).
"""
from __future__ import annotations

import re
import time
import hashlib
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.optimizers import Adam

from config import CFG, NUM_CLASSES, MODELS_DIR, DATA_DIR


# ─── 1. News fetcher ──────────────────────────────────────────────────────────

class NewsFetcher:
    """
    Fetches headlines from Yahoo Finance RSS.
    No API key required. Extend with NewsAPI / Alpaca for richer coverage.
    """

    YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"

    def __init__(self, cache_dir: Path = DATA_DIR):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True)

    def _cache_key(self, ticker: str, date_str: str) -> Path:
        h = hashlib.md5(f"{ticker}_{date_str}".encode()).hexdigest()[:8]
        return self.cache_dir / f"news_{ticker}_{date_str}_{h}.json"

    def fetch_headlines(
        self,
        ticker: str,
        start: str,
        end: Optional[str] = None,
        max_per_day: int = 10,
    ) -> Dict[str, List[str]]:
        """
        Returns dict: {"2024-01-15": ["headline1", "headline2", ...], ...}
        Falls back to cached data if available.
        """
        cache_path = self.cache_dir / f"{ticker}_headlines_cache.json"
        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)

        headlines_by_date: Dict[str, List[str]] = {}

        # ── Yahoo Finance RSS (last ~30 days, refresh daily) ──────────
        try:
            url  = self.YAHOO_RSS.format(ticker=ticker)
            resp = requests.get(url, timeout=10)
            if resp.ok:
                items = re.findall(
                    r"<item>.*?<title>(.*?)</title>.*?<pubDate>(.*?)</pubDate>.*?</item>",
                    resp.text, re.DOTALL
                )
                for title, pub_date in items:
                    title = re.sub(r"<[^>]+>", "", title).strip()
                    try:
                        dt = pd.to_datetime(pub_date, utc=True).strftime("%Y-%m-%d")
                    except Exception:
                        continue
                    headlines_by_date.setdefault(dt, [])
                    if len(headlines_by_date[dt]) < max_per_day:
                        headlines_by_date[dt].append(title)
        except Exception as e:
            print(f"[News] RSS fetch failed: {e}")

        # Cache results
        with open(cache_path, "w") as f:
            json.dump(headlines_by_date, f)

        return headlines_by_date

    @staticmethod
    def build_daily_series(
        headlines_by_date: Dict[str, List[str]],
        date_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Align headlines to a DatetimeIndex.
        Returns Series of list[str] (empty list on days with no news).
        """
        ser = pd.Series(
            [headlines_by_date.get(d.strftime("%Y-%m-%d"), []) for d in date_index],
            index=date_index,
        )
        return ser


# ─── 2. Encoder ───────────────────────────────────────────────────────────────

class NewsEncoder:
    """Encodes lists of headlines into fixed-dim daily embeddings."""

    def __init__(self, cfg=None):
        if cfg is None:
            cfg = CFG.nlp
        self.cfg = cfg
        self._model = None

    def _load_model(self):
        if self._model is None:
            if self.cfg.encoder == "sentence_transformers":
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.cfg.st_model_name)
                print(f"[Encoder] Loaded SentenceTransformer: {self.cfg.st_model_name}")
            elif self.cfg.encoder == "finbert":
                from transformers import AutoTokenizer, AutoModel
                import torch
                self._tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
                self._model = AutoModel.from_pretrained("ProsusAI/finbert")
                self._model.eval()
                print("[Encoder] Loaded FinBERT")
            else:
                raise ValueError(f"Unknown encoder: {self.cfg.encoder}")

    def encode_headlines(self, headlines: List[str]) -> np.ndarray:
        """
        Encode a list of headlines → mean-pooled embedding vector.
        Returns zeros if no headlines.
        """
        if not headlines:
            return np.zeros(self.cfg.embedding_dim, dtype=np.float32)

        self._load_model()

        if self.cfg.encoder == "sentence_transformers":
            embeddings = self._model.encode(
                headlines, batch_size=32, show_progress_bar=False, normalize_embeddings=True
            )
        elif self.cfg.encoder == "finbert":
            import torch
            embeddings = []
            for text in headlines:
                inputs = self._tok(text, return_tensors="pt", truncation=True, max_length=64)
                with torch.no_grad():
                    out = self._model(**inputs)
                emb = out.last_hidden_state[:, 0, :].squeeze().numpy()
                embeddings.append(emb)
            embeddings = np.array(embeddings)

        return embeddings.mean(axis=0).astype(np.float32)

    def encode_series(
        self,
        daily_headlines: pd.Series,
        cache_path: Optional[Path] = None,
    ) -> np.ndarray:
        """
        Encode a full DatetimeIndex-aligned series of headline lists.
        Returns (N_days, embedding_dim) float32 array.
        Caches to avoid re-running expensive encoding.
        """
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)

        embeddings = []
        for date, headlines in daily_headlines.items():
            emb = self.encode_headlines(headlines)
            embeddings.append(emb)

        result = np.array(embeddings, dtype=np.float32)

        if cache_path is not None:
            np.save(cache_path, result)

        return result


# ─── 3. Window builder for NLP ───────────────────────────────────────────────

def build_nlp_windows(
    daily_embeddings: np.ndarray,
    labels: np.ndarray,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide window over (daily_embeddings, labels).
    Returns X (N, lookback, embedding_dim), y (N,)
    """
    X_list, y_list = [], []
    for i in range(lookback, len(daily_embeddings)):
        if np.isnan(labels[i]):
            continue
        window = daily_embeddings[i - lookback : i]
        X_list.append(window)
        y_list.append(int(labels[i]))

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


# ─── 4. Model architecture ───────────────────────────────────────────────────

def build_news_lstm(cfg=None) -> Model:
    """
    LSTM for daily news embeddings.

    Input : (lookback_days, embedding_dim)
    Output: (NUM_CLASSES,) softmax proba
    """
    if cfg is None:
        cfg = CFG.nlp

    inp = keras.Input(shape=(cfg.news_lookback_days, cfg.embedding_dim), name="news_embed")

    # Project embeddings down first (reduces params)
    x = layers.Dense(128, activation="gelu", name="proj")(inp)
    x = layers.LayerNormalization(name="proj_ln")(x)
    x = layers.Dropout(cfg.dropout, name="proj_drop")(x)

    # LSTM stack
    for i, units in enumerate(cfg.lstm_units):
        return_seq = i < len(cfg.lstm_units) - 1
        x = layers.LSTM(
            units,
            return_sequences=return_seq,
            dropout=cfg.dropout,
            recurrent_dropout=0.1,
            name=f"lstm_{i}",
        )(x)

    # Dense head
    for i, units in enumerate(cfg.dense_units):
        x = layers.Dense(units, activation="gelu", name=f"dense_{i}")(x)
        x = layers.Dropout(cfg.dropout, name=f"drop_{i}")(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax", name="proba")(x)

    model = Model(inputs=inp, outputs=out, name="NewsLSTM")
    model.compile(
        optimizer=Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─── 5. Training ─────────────────────────────────────────────────────────────

def train_news_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: Dict[int, float],
    cfg=None,
    save_dir: Optional[Path] = None,
    ticker: str = "model",
) -> Tuple[Model, dict]:
    if cfg is None:
        cfg = CFG.nlp
    if save_dir is None:
        save_dir = MODELS_DIR

    model = build_news_lstm(cfg)
    if CFG.verbose:
        model.summary()

    ckpt_path = str(save_dir / f"{ticker}_news_best.keras")
    cb_list = [
        callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=cfg.early_stop_patience,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1 if CFG.verbose else 0,
    )
    return model, history.history


def predict_proba_news(model: Model, X: np.ndarray) -> np.ndarray:
    return model.predict(X, verbose=0)


def load_news_model(ticker: str, save_dir: Optional[Path] = None) -> Model:
    if save_dir is None:
        save_dir = MODELS_DIR
    return keras.models.load_model(save_dir / f"{ticker}_news_best.keras")


# ─── 6. Full NLP dataset builder ─────────────────────────────────────────────

def build_nlp_dataset(
    ticker: str,
    price_dates: pd.DatetimeIndex,
    price_labels: pd.Series,
    cfg=None,
) -> Dict:
    """
    Build the NLP dataset aligned to price_dates.

    Args:
        ticker       : stock ticker
        price_dates  : DatetimeIndex from technical pipeline (aligned labels)
        price_labels : pd.Series of integer class labels (same index)
        cfg          : NLPModelConfig

    Returns dict with X_train, y_train, X_val, y_val, X_test, y_test
    """
    if cfg is None:
        cfg = CFG.nlp

    fetcher = NewsFetcher()
    encoder = NewsEncoder(cfg)

    print(f"[NLP] Fetching news for {ticker}...")
    raw_news = fetcher.fetch_headlines(
        ticker,
        start=str(price_dates.min().date()),
        max_per_day=cfg.max_articles_per_day,
    )
    daily_series = fetcher.build_daily_series(raw_news, price_dates)

    cache_path = DATA_DIR / f"{ticker}_embeddings.npy"
    print("[NLP] Encoding headlines...")
    embeddings = encoder.encode_series(daily_series, cache_path)

    print("[NLP] Building NLP windows...")
    labels_arr = price_labels.values.astype(np.float32)
    # NaN padding for label alignment
    labels_arr[-cfg.news_lookback_days:] = np.nan

    X, y = build_nlp_windows(embeddings, labels_arr, cfg.news_lookback_days)
    print(f"[NLP] Windows: {X.shape}")

    # Use same temporal split ratios
    from data.pipeline import temporal_split, compute_class_weights
    splits = temporal_split(X, y)

    return {
        "splits": splits,
        "class_weights": compute_class_weights(splits["y_train"]),
        "embedding_dim": cfg.embedding_dim,
    }
