"""
data/pipeline.py — Full data pipeline.

Handles:
  • Downloading OHLCV + SPY + VIX via yfinance
  • Computing ~25 technical features with pandas-ta
  • Labeling: forward return bucketed into TARGET_CLASSES
  • Building (X, y) windows for LSTM input
  • Train / val / test split (no leakage — time-ordered)
  • Scaling (fitted only on train fold)
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_ta as ta
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from tqdm import tqdm

from config import CFG, TARGET_CLASSES, DATA_DIR


# ─── 1. Download ─────────────────────────────────────────────────────────────

def download_ohlcv(
    ticker: str,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Download and cache OHLCV data for a ticker."""
    cache_path = DATA_DIR / f"{ticker}_ohlcv.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    if cache:
        df.to_parquet(cache_path)
    return df


def download_market_context(
    start: str = "2010-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Download SPY and VIX for market context features."""
    spy = download_ohlcv("SPY", start, end)["close"].rename("spy_close")
    try:
        vix = download_ohlcv("^VIX", start, end)["close"].rename("vix_close")
        ctx = pd.concat([spy, vix], axis=1)
    except Exception:
        ctx = spy.to_frame()
        ctx["vix_close"] = np.nan
    return ctx


# ─── 2. Feature engineering ──────────────────────────────────────────────────

def compute_features(df: pd.DataFrame, ctx: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """
    Compute all technical features. Returns DataFrame with same index as df.
    NaN rows (from indicator warmup) are kept — caller handles dropna.
    """
    if cfg is None:
        cfg = CFG.technical

    feat = pd.DataFrame(index=df.index)

    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    # ── Raw OHLCV ──────────────────────────────────────────────────────────
    if cfg.use_ohlcv:
        feat["open"]   = o
        feat["high"]   = h
        feat["low"]    = l
        feat["close"]  = c
        feat["volume"] = v

    # ── Returns ───────────────────────────────────────────────────────────
    if cfg.use_returns:
        feat["ret_1d"]     = c.pct_change(1)
        feat["ret_5d"]     = c.pct_change(5)
        feat["log_ret_1d"] = np.log(c / c.shift(1))
        feat["hl_range"]   = (h - l) / c          # daily range as fraction

    # ── Moving averages (price normalised) ────────────────────────────────
    if cfg.use_ema:
        feat["ema9_ratio"]  = c / c.ewm(span=9,  adjust=False).mean() - 1
        feat["ema21_ratio"] = c / c.ewm(span=21, adjust=False).mean() - 1
        feat["ema50_ratio"] = c / c.ewm(span=50, adjust=False).mean() - 1

    if cfg.use_sma200:
        feat["sma200_ratio"] = c / c.rolling(200).mean() - 1

    # ── VWAP (daily approx: cumulative) ───────────────────────────────────
    if cfg.use_vwap:
        typical = (h + l + c) / 3
        feat["vwap_ratio"] = c / (typical * v).rolling(20).sum() * v.rolling(20).sum() - 1

    # ── RSI ───────────────────────────────────────────────────────────────
    if cfg.use_rsi:
        feat["rsi14"] = ta.rsi(c, length=14) / 100.0   # normalised [0,1]

    # ── MACD ──────────────────────────────────────────────────────────────
    if cfg.use_macd:
        macd_df = ta.macd(c, fast=12, slow=26, signal=9)
        feat["macd_hist_norm"] = macd_df["MACDh_12_26_9"] / c   # price-relative

    # ── Stochastic ────────────────────────────────────────────────────────
    if cfg.use_stoch:
        stoch_df = ta.stoch(h, l, c, k=14, d=3)
        feat["stoch_k"] = stoch_df["STOCHk_14_3_3"] / 100.0
        feat["stoch_d"] = stoch_df["STOCHd_14_3_3"] / 100.0

    # ── Bollinger Bands ───────────────────────────────────────────────────
    if cfg.use_bbands:
        bb = ta.bbands(c, length=20, std=2)
        feat["bb_pos"]   = (c - bb["BBL_20_2.0"]) / (bb["BBU_20_2.0"] - bb["BBL_20_2.0"] + 1e-9)
        feat["bb_width"] = (bb["BBU_20_2.0"] - bb["BBL_20_2.0"]) / bb["BBM_20_2.0"]

    # ── ATR ───────────────────────────────────────────────────────────────
    if cfg.use_atr:
        feat["atr14_norm"] = ta.atr(h, l, c, length=14) / c   # price-relative

    # ── Historical volatility ─────────────────────────────────────────────
    if cfg.use_hist_vol:
        log_ret = np.log(c / c.shift(1))
        feat["hist_vol20"] = log_ret.rolling(20).std() * np.sqrt(252)

    # ── OBV ───────────────────────────────────────────────────────────────
    if cfg.use_obv:
        obv = ta.obv(c, v)
        feat["obv_norm"] = (obv - obv.rolling(20).mean()) / (obv.rolling(20).std() + 1e-9)

    # ── Volume ratio ──────────────────────────────────────────────────────
    if cfg.use_volume_ratio:
        feat["vol_ratio20"] = v / v.rolling(20).mean()

    # ── MFI ───────────────────────────────────────────────────────────────
    if cfg.use_mfi:
        feat["mfi14"] = ta.mfi(h, l, c, v, length=14) / 100.0

    # ── Market context ────────────────────────────────────────────────────
    ctx_aligned = ctx.reindex(df.index, method="ffill")

    if cfg.use_spy_corr:
        ticker_log = np.log(c / c.shift(1))
        spy_log    = np.log(ctx_aligned["spy_close"] / ctx_aligned["spy_close"].shift(1))
        feat["spy_corr20"] = ticker_log.rolling(20).corr(spy_log)

    if cfg.use_vix and "vix_close" in ctx_aligned.columns:
        feat["vix_norm"] = ctx_aligned["vix_close"] / ctx_aligned["vix_close"].rolling(60).mean() - 1

    return feat


# ─── 3. Labeling ─────────────────────────────────────────────────────────────

def make_labels(
    close: pd.Series,
    forward_days: int,
    thresholds: List[int] = TARGET_CLASSES,
) -> pd.Series:
    """
    Compute forward return over `forward_days` and bucket into class indices.

    Classes (default):
      0 → return < +5%    (flat / bearish)
      1 → +5%  ≤ r < +10%
      2 → +10% ≤ r < +15%
      3 → +15% ≤ r < +20%
      4 → r ≥ +20%
    """
    fwd_return = close.shift(-forward_days) / close - 1   # pct as decimal

    pct_thresholds = [t / 100.0 for t in thresholds]

    def bucket(r):
        if pd.isna(r):
            return np.nan
        for i in range(len(pct_thresholds) - 1, 0, -1):
            if r >= pct_thresholds[i]:
                return i
        return 0

    return fwd_return.apply(bucket)


# ─── 4. Window builder ───────────────────────────────────────────────────────

def build_windows(
    features: pd.DataFrame,
    labels: pd.Series,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a window of size `lookback` over aligned (features, labels).
    Returns:
        X : (N, lookback, n_features)
        y : (N,) integer class indices
    """
    feat_arr = features.values.astype(np.float32)
    lbl_arr  = labels.values

    X_list, y_list = [], []
    for i in range(lookback, len(feat_arr)):
        if np.isnan(lbl_arr[i]):
            continue
        window = feat_arr[i - lookback : i]
        if np.isnan(window).mean() > 0.05:   # skip windows with >5% NaNs
            continue
        # Fill residual NaNs with column mean (shouldn't be many)
        col_means = np.nanmean(window, axis=0)
        inds = np.where(np.isnan(window))
        window[inds] = np.take(col_means, inds[1])
        X_list.append(window)
        y_list.append(int(lbl_arr[i]))

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


# ─── 5. Train / Val / Test split + scaling ────────────────────────────────────

def temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Time-ordered split — no shuffling, no leakage."""
    n = len(X)
    i_train = int(n * train_ratio)
    i_val   = int(n * (train_ratio + val_ratio))

    return {
        "X_train": X[:i_train],
        "y_train": y[:i_train],
        "X_val":   X[i_train:i_val],
        "y_val":   y[i_train:i_val],
        "X_test":  X[i_val:],
        "y_test":  y[i_val:],
    }


def scale_splits(
    splits: Dict[str, np.ndarray],
    scaler_path: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], RobustScaler]:
    """
    Fit RobustScaler on train set, transform all splits.
    Scaler is fitted on flattened (N*T, F) then applied per timestep.
    """
    X_tr = splits["X_train"]
    n_train, T, F = X_tr.shape

    scaler = RobustScaler()
    scaler.fit(X_tr.reshape(-1, F))

    def _scale(X):
        n, t, f = X.shape
        return scaler.transform(X.reshape(-1, f)).reshape(n, t, f)

    scaled = {k: v for k, v in splits.items()}   # copy labels unchanged
    for key in ["X_train", "X_val", "X_test"]:
        scaled[key] = _scale(splits[key])

    if scaler_path is not None:
        joblib.dump(scaler, scaler_path)

    return scaled, scaler


def compute_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


# ─── 6. Master pipeline function ─────────────────────────────────────────────

def build_technical_dataset(
    ticker: str,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cfg=None,
    cache: bool = True,
    scaler_save_path: Optional[Path] = None,
) -> Dict:
    """
    End-to-end pipeline for a single ticker.

    Returns dict with:
      splits      : {"X_train", "y_train", "X_val", "y_val", "X_test", "y_test"}
      scaler      : fitted RobustScaler
      class_weights : {class_idx: weight}
      feature_names : list of feature column names
      dates       : index of all valid windows
    """
    if cfg is None:
        cfg = CFG.technical

    print(f"[Pipeline] Downloading {ticker}...")
    df  = download_ohlcv(ticker, start, end, cache)
    ctx = download_market_context(start, end)

    print("[Pipeline] Computing features...")
    features = compute_features(df, ctx, cfg)

    print("[Pipeline] Labeling...")
    labels = make_labels(df["close"], cfg.forward_days)

    # Align and drop NaN rows (indicator warmup + last forward_days rows)
    combined = features.join(labels.rename("label")).dropna()
    feat_clean  = combined.drop(columns=["label"])
    label_clean = combined["label"].astype(int)

    print(f"[Pipeline] Clean samples: {len(feat_clean)} | Features: {feat_clean.shape[1]}")

    print("[Pipeline] Building windows...")
    X, y = build_windows(feat_clean, label_clean, cfg.lookback_days)
    print(f"[Pipeline] Windows: {X.shape}")

    print("[Pipeline] Splitting...")
    splits = temporal_split(X, y, cfg.train_ratio, cfg.val_ratio)

    print("[Pipeline] Scaling...")
    if scaler_save_path is None:
        scaler_save_path = DATA_DIR / f"{ticker}_scaler.pkl"
    splits_scaled, scaler = scale_splits(splits, scaler_save_path)

    class_weights = compute_class_weights(splits_scaled["y_train"])
    print(f"[Pipeline] Class distribution (train): "
          f"{ {c: int((splits_scaled['y_train']==c).sum()) for c in range(5)} }")

    return {
        "splits": splits_scaled,
        "scaler": scaler,
        "class_weights": class_weights,
        "feature_names": list(feat_clean.columns),
        "n_features": feat_clean.shape[1],
    }


# ─── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = build_technical_dataset("AAPL", start="2015-01-01")
    sp = result["splits"]
    print(f"\nTrain: {sp['X_train'].shape} | Val: {sp['X_val'].shape} | Test: {sp['X_test'].shape}")
    print(f"Features ({result['n_features']}): {result['feature_names']}")
    print(f"Class weights: {result['class_weights']}")
