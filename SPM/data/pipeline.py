from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from config import CFG, TARGET_CLASSES, DATA_DIR


# ─── Индикаторы без pandas_ta ────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = close.ewm(span=fast,   adjust=False).mean()
    ema_slow   = close.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line= macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bbands(close: pd.Series, period=20, std=2):
    mid   = close.rolling(period).mean()
    sigma = close.rolling(period).std()
    upper = mid + std * sigma
    lower = mid - std * sigma
    return upper, mid, lower


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _stoch(high: pd.Series, low: pd.Series, close: pd.Series,
           k=14, d=3) -> Tuple[pd.Series, pd.Series]:
    low_min  = low.rolling(k).min()
    high_max = high.rolling(k).max()
    stoch_k  = 100 * (close - low_min) / (high_max - low_min + 1e-9)
    stoch_d  = stoch_k.rolling(d).mean()
    return stoch_k, stoch_d


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def _mfi(high: pd.Series, low: pd.Series, close: pd.Series,
         volume: pd.Series, period=14) -> pd.Series:
    typical   = (high + low + close) / 3
    raw_flow  = typical * volume
    direction = np.sign(typical.diff()).fillna(0)
    pos_flow  = (raw_flow * (direction > 0)).rolling(period).sum()
    neg_flow  = (raw_flow * (direction < 0)).rolling(period).sum()
    mfr       = pos_flow / (neg_flow + 1e-9)
    return 100 - (100 / (1 + mfr))


# ─── Download ─────────────────────────────────────────────────────────────────

def download_ohlcv(ticker, start="2000-01-01", end=None, cache=True):
    cache_path = DATA_DIR / f"{ticker}_ohlcv.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df.index   = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    if cache:
        df.to_parquet(cache_path)
    return df


def download_market_context(start="2000-01-01", end=None):
    spy = download_ohlcv("SPY", start, end)["close"].rename("spy_close")
    try:
        vix = download_ohlcv("^VIX", start, end)["close"].rename("vix_close")
        ctx = pd.concat([spy, vix], axis=1)
    except Exception:
        ctx = spy.to_frame()
        ctx["vix_close"] = np.nan
    return ctx


# ─── Feature engineering ──────────────────────────────────────────────────────

def compute_features(df, ctx, cfg=None):
    if cfg is None:
        cfg = CFG.technical

    feat = pd.DataFrame(index=df.index)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    if cfg.use_ohlcv:
        feat["open"]   = o
        feat["high"]   = h
        feat["low"]    = l
        feat["close"]  = c
        feat["volume"] = v

    if cfg.use_returns:
        feat["ret_1d"]     = c.pct_change(1)
        feat["ret_5d"]     = c.pct_change(5)
        feat["log_ret_1d"] = np.log(c / c.shift(1))
        feat["hl_range"]   = (h - l) / c

    if cfg.use_ema:
        feat["ema9_ratio"]  = c / c.ewm(span=9,  adjust=False).mean() - 1
        feat["ema21_ratio"] = c / c.ewm(span=21, adjust=False).mean() - 1
        feat["ema50_ratio"] = c / c.ewm(span=50, adjust=False).mean() - 1

    if cfg.use_sma200:
        feat["sma200_ratio"] = c / c.rolling(200).mean() - 1

    if cfg.use_vwap:
        typical = (h + l + c) / 3
        denom   = v.rolling(20).sum()
        feat["vwap_ratio"] = c / ((typical * v).rolling(20).sum() / (denom + 1e-9)) - 1

    if cfg.use_rsi:
        feat["rsi14"] = _rsi(c, 14) / 100.0

    if cfg.use_macd:
        _, _, hist = _macd(c)
        feat["macd_hist_norm"] = hist / (c + 1e-9)

    if cfg.use_stoch:
        sk, sd = _stoch(h, l, c)
        feat["stoch_k"] = sk / 100.0
        feat["stoch_d"] = sd / 100.0

    if cfg.use_bbands:
        upper, mid, lower = _bbands(c)
        feat["bb_pos"]   = (c - lower) / (upper - lower + 1e-9)
        feat["bb_width"] = (upper - lower) / (mid + 1e-9)

    if cfg.use_atr:
        feat["atr14_norm"] = _atr(h, l, c, 14) / (c + 1e-9)

    if cfg.use_hist_vol:
        log_ret = np.log(c / c.shift(1))
        feat["hist_vol20"] = log_ret.rolling(20).std() * np.sqrt(252)

    if cfg.use_obv:
        obv = _obv(c, v)
        feat["obv_norm"] = (obv - obv.rolling(20).mean()) / (obv.rolling(20).std() + 1e-9)

    if cfg.use_volume_ratio:
        feat["vol_ratio20"] = v / (v.rolling(20).mean() + 1e-9)

    if cfg.use_mfi:
        feat["mfi14"] = _mfi(h, l, c, v, 14) / 100.0

    ctx_aligned = ctx.reindex(df.index, method="ffill")

    if cfg.use_spy_corr:
        ticker_log = np.log(c / c.shift(1))
        spy_log    = np.log(ctx_aligned["spy_close"] / ctx_aligned["spy_close"].shift(1))
        feat["spy_corr20"] = ticker_log.rolling(20).corr(spy_log)

    if cfg.use_vix and "vix_close" in ctx_aligned.columns:
        vix_ma = ctx_aligned["vix_close"].rolling(60).mean()
        feat["vix_norm"] = ctx_aligned["vix_close"] / (vix_ma + 1e-9) - 1

    return feat


# ─── Labels ───────────────────────────────────────────────────────────────────

def make_labels(close, forward_days, thresholds=TARGET_CLASSES):
    fwd_return     = close.shift(-forward_days) / close - 1
    pct_thresholds = [t / 100.0 for t in thresholds]

    def bucket(r):
        if pd.isna(r): return np.nan
        for i in range(len(pct_thresholds) - 1, 0, -1):
            if r >= pct_thresholds[i]: return i
        return 0

    return fwd_return.apply(bucket)


# ─── Windows ──────────────────────────────────────────────────────────────────

def build_windows(features, labels, lookback):
    feat_arr = features.values.astype(np.float32)
    lbl_arr  = labels.values
    X_list, y_list = [], []
    for i in range(lookback, len(feat_arr)):
        if np.isnan(lbl_arr[i]): continue
        window = feat_arr[i - lookback: i]
        if np.isnan(window).mean() > 0.05: continue
        col_means        = np.nanmean(window, axis=0)
        inds             = np.where(np.isnan(window))
        window[inds]     = np.take(col_means, inds[1])
        X_list.append(window)
        y_list.append(int(lbl_arr[i]))
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


# ─── Split & scale ────────────────────────────────────────────────────────────

def temporal_split(X, y, train_ratio=0.70, val_ratio=0.15):
    n       = len(X)
    i_train = int(n * train_ratio)
    i_val   = int(n * (train_ratio + val_ratio))
    return {
        "X_train": X[:i_train],    "y_train": y[:i_train],
        "X_val":   X[i_train:i_val], "y_val": y[i_train:i_val],
        "X_test":  X[i_val:],      "y_test":  y[i_val:],
    }


def scale_splits(splits, scaler_path=None):
    X_tr    = splits["X_train"]
    _, T, F = X_tr.shape
    scaler  = RobustScaler()
    scaler.fit(X_tr.reshape(-1, F))

    def _scale(X):
        n, t, f = X.shape
        return scaler.transform(X.reshape(-1, f)).reshape(n, t, f)

    scaled = {k: v for k, v in splits.items()}
    for key in ["X_train", "X_val", "X_test"]:
        scaled[key] = _scale(splits[key])
    if scaler_path is not None:
        joblib.dump(scaler, scaler_path)
    return scaled, scaler


def compute_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


# ─── Master builder ───────────────────────────────────────────────────────────

def build_technical_dataset(ticker, start="2000-01-01", end=None,
                             cfg=None, cache=True, scaler_save_path=None):
    if cfg is None:
        cfg = CFG.technical
    df       = download_ohlcv(ticker, start, end, cache)
    ctx      = download_market_context(start, end)
    features = compute_features(df, ctx, cfg)
    labels   = make_labels(df["close"], cfg.forward_days)
    combined = features.join(labels.rename("label")).dropna()
    feat_clean  = combined.drop(columns=["label"])
    label_clean = combined["label"].astype(int)
    X, y     = build_windows(feat_clean, label_clean, cfg.lookback_days)
    splits   = temporal_split(X, y, cfg.train_ratio, cfg.val_ratio)
    splits_scaled, scaler = scale_splits(splits, scaler_save_path)
    cw = compute_class_weights(splits_scaled["y_train"])
    return {
        "splits":       splits_scaled,
        "scaler":       scaler,
        "class_weights": cw,
        "feature_names": list(feat_clean.columns),
        "n_features":    feat_clean.shape[1],
    }
