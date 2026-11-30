"""
apply_fixes.py — Применяет все исправления к проекту.
Запускать ОДИН РАЗ после распаковки zip в Colab:

    python apply_fixes.py

Что исправляет:
  1. pipeline.py     — MultiIndex колонки в новом yfinance
  2. fundamental.py  — новый yfinance API (Title Case) + XGBoost без early_stopping в фолдах
  3. config.py       — min_quarters: 8 → 4
  4. sectors.py      — без изменений (уже правильный)
"""
import os, sys, textwrap

BASE = os.path.dirname(os.path.abspath(__file__))

def write(rel_path, content):
    full = os.path.join(BASE, rel_path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'w', encoding='utf-8') as f:
        f.write(textwrap.dedent(content).lstrip('\n'))
    print(f"  ✓ {rel_path}")


# ═══════════════════════════════════════════════════════════════════
# FIX 1: data/pipeline.py — MultiIndex fix для нового yfinance
# ═══════════════════════════════════════════════════════════════════
write('data/pipeline.py', '''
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
from config import CFG, TARGET_CLASSES, DATA_DIR


def download_ohlcv(ticker, start="2000-01-01", end=None, cache=True):
    cache_path = DATA_DIR / f"{ticker}_ohlcv.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    # Новый yfinance возвращает MultiIndex — убираем
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index)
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


def compute_features(df, ctx, cfg=None):
    if cfg is None:
        cfg = CFG.technical
    feat = pd.DataFrame(index=df.index)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    if cfg.use_ohlcv:
        feat["open"] = o; feat["high"] = h
        feat["low"]  = l; feat["close"] = c; feat["volume"] = v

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
        feat["vwap_ratio"] = c / ((typical * v).rolling(20).sum() / v.rolling(20).sum()) - 1

    if cfg.use_rsi:
        rsi = ta.rsi(c, length=14)
        if rsi is not None:
            feat["rsi14"] = rsi / 100.0

    if cfg.use_macd:
        macd_df = ta.macd(c, fast=12, slow=26, signal=9)
        if macd_df is not None and "MACDh_12_26_9" in macd_df.columns:
            feat["macd_hist_norm"] = macd_df["MACDh_12_26_9"] / c

    if cfg.use_stoch:
        stoch_df = ta.stoch(h, l, c, k=14, d=3)
        if stoch_df is not None and "STOCHk_14_3_3" in stoch_df.columns:
            feat["stoch_k"] = stoch_df["STOCHk_14_3_3"] / 100.0
            feat["stoch_d"] = stoch_df["STOCHd_14_3_3"] / 100.0

    if cfg.use_bbands:
        bb = ta.bbands(c, length=20, std=2)
        if bb is not None and "BBL_20_2.0" in bb.columns:
            feat["bb_pos"]   = (c - bb["BBL_20_2.0"]) / (bb["BBU_20_2.0"] - bb["BBL_20_2.0"] + 1e-9)
            feat["bb_width"] = (bb["BBU_20_2.0"] - bb["BBL_20_2.0"]) / bb["BBM_20_2.0"]

    if cfg.use_atr:
        atr = ta.atr(h, l, c, length=14)
        if atr is not None:
            feat["atr14_norm"] = atr / c

    if cfg.use_hist_vol:
        log_ret = np.log(c / c.shift(1))
        feat["hist_vol20"] = log_ret.rolling(20).std() * np.sqrt(252)

    if cfg.use_obv:
        obv = ta.obv(c, v)
        if obv is not None:
            feat["obv_norm"] = (obv - obv.rolling(20).mean()) / (obv.rolling(20).std() + 1e-9)

    if cfg.use_volume_ratio:
        feat["vol_ratio20"] = v / v.rolling(20).mean()

    if cfg.use_mfi:
        mfi = ta.mfi(h, l, c, v, length=14)
        if mfi is not None:
            feat["mfi14"] = mfi / 100.0

    ctx_aligned = ctx.reindex(df.index, method="ffill")

    if cfg.use_spy_corr:
        ticker_log = np.log(c / c.shift(1))
        spy_log    = np.log(ctx_aligned["spy_close"] / ctx_aligned["spy_close"].shift(1))
        feat["spy_corr20"] = ticker_log.rolling(20).corr(spy_log)

    if cfg.use_vix and "vix_close" in ctx_aligned.columns:
        feat["vix_norm"] = ctx_aligned["vix_close"] / ctx_aligned["vix_close"].rolling(60).mean() - 1

    return feat


def make_labels(close, forward_days, thresholds=TARGET_CLASSES):
    fwd_return = close.shift(-forward_days) / close - 1
    pct_thresholds = [t / 100.0 for t in thresholds]
    def bucket(r):
        if pd.isna(r): return np.nan
        for i in range(len(pct_thresholds) - 1, 0, -1):
            if r >= pct_thresholds[i]: return i
        return 0
    return fwd_return.apply(bucket)


def build_windows(features, labels, lookback):
    feat_arr = features.values.astype(np.float32)
    lbl_arr  = labels.values
    X_list, y_list = [], []
    for i in range(lookback, len(feat_arr)):
        if np.isnan(lbl_arr[i]): continue
        window = feat_arr[i - lookback: i]
        if np.isnan(window).mean() > 0.05: continue
        col_means = np.nanmean(window, axis=0)
        inds = np.where(np.isnan(window))
        window[inds] = np.take(col_means, inds[1])
        X_list.append(window)
        y_list.append(int(lbl_arr[i]))
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


def temporal_split(X, y, train_ratio=0.70, val_ratio=0.15):
    n = len(X)
    i_train = int(n * train_ratio)
    i_val   = int(n * (train_ratio + val_ratio))
    return {
        "X_train": X[:i_train], "y_train": y[:i_train],
        "X_val":   X[i_train:i_val], "y_val": y[i_train:i_val],
        "X_test":  X[i_val:],  "y_test":  y[i_val:],
    }


def scale_splits(splits, scaler_path=None):
    X_tr = splits["X_train"]
    _, T, F = X_tr.shape
    scaler = RobustScaler()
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


def build_technical_dataset(ticker, start="2000-01-01", end=None,
                             cfg=None, cache=True, scaler_save_path=None):
    if cfg is None:
        cfg = CFG.technical
    df  = download_ohlcv(ticker, start, end, cache)
    ctx = download_market_context(start, end)
    features = compute_features(df, ctx, cfg)
    labels   = make_labels(df["close"], cfg.forward_days)
    combined = features.join(labels.rename("label")).dropna()
    feat_clean  = combined.drop(columns=["label"])
    label_clean = combined["label"].astype(int)
    X, y = build_windows(feat_clean, label_clean, cfg.lookback_days)
    splits = temporal_split(X, y, cfg.train_ratio, cfg.val_ratio)
    splits_scaled, scaler = scale_splits(splits, scaler_save_path)
    cw = compute_class_weights(splits_scaled["y_train"])
    return {
        "splits": splits_scaled, "scaler": scaler,
        "class_weights": cw,
        "feature_names": list(feat_clean.columns),
        "n_features": feat_clean.shape[1],
    }
''')


# ═══════════════════════════════════════════════════════════════════
# FIX 2: models/fundamental.py — новый yfinance API + XGBoost фикс
# ═══════════════════════════════════════════════════════════════════
write('models/fundamental.py', '''
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import json, joblib
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import List, Optional, Tuple
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import log_loss
import xgboost as xgb
from config import CFG, NUM_CLASSES, TARGET_CLASSES, CLASS_LABELS, DATA_DIR, MODELS_DIR

def _fund_dir():
    d = MODELS_DIR / "fundamental"; d.mkdir(parents=True, exist_ok=True); return d

def FUND_MODEL_PATH():  return _fund_dir() / "fund_model.pkl"
def FUND_SCALER_PATH(): return _fund_dir() / "fund_scaler.pkl"
def FUND_META_PATH():   return _fund_dir() / "fund_meta.json"
def FUND_CACHE_PATH():  return DATA_DIR    / "fundamental_data.parquet"

def _get(df, key, col):
    try:
        if df is None or df.empty or key not in df.index: return np.nan
        v = df.loc[key, col]
        return float(v) if pd.notna(v) else np.nan
    except: return np.nan

def fetch_quarterly(ticker):
    try:
        t = yf.Ticker(ticker)
        inc, bal, cf = t.quarterly_financials, t.quarterly_balance_sheet, t.quarterly_cashflow
        if inc is None or inc.empty: return pd.DataFrame()
        records = []
        for date in inc.columns:
            r = {"ticker": ticker, "report_date": date}
            r["revenue"]             = _get(inc, "Total Revenue",    date)
            r["gross_profit"]        = _get(inc, "Gross Profit",     date)
            r["operating_income"]    = _get(inc, "Operating Income", date)
            r["net_income"]          = _get(inc, "Net Income",       date)
            r["interest_expense"]    = _get(inc, "Tax Provision",    date)
            r["total_assets"]        = _get(bal, "Total Assets",                            date)
            r["total_liabilities"]   = _get(bal, "Total Liabilities Net Minority Interest", date)
            r["stockholders_equity"] = _get(bal, "Stockholders Equity",                     date)
            r["total_debt"]          = _get(bal, "Total Debt",                               date)
            r["cash"]                = _get(bal, "Cash And Cash Equivalents",                date)
            r["current_assets"]      = _get(bal, "Current Assets",                           date)
            r["current_liabilities"] = _get(bal, "Current Liabilities",                      date)
            r["operating_cashflow"]  = _get(cf,  "Operating Cash Flow",                      date)
            r["capex"]               = _get(cf,  "Capital Expenditure",                      date)
            r["dividends_paid"]      = _get(cf,  "Common Stock Dividend Paid",                date)
            ocf  = r["operating_cashflow"] if not np.isnan(r["operating_cashflow"]) else 0
            capx = r["capex"]              if not np.isnan(r["capex"])              else 0
            r["free_cashflow"] = ocf + capx
            records.append(r)
        df_out = pd.DataFrame(records)
        df_out["report_date"] = pd.to_datetime(df_out["report_date"])
        return df_out.sort_values("report_date").reset_index(drop=True)
    except Exception as e:
        print(f"    [Fund] {ticker}: {e}"); return pd.DataFrame()

def fetch_prices(ticker, start, end):
    try:
        h = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(h.columns, pd.MultiIndex): h.columns = h.columns.get_level_values(0)
        return h["Close"].dropna()
    except: return pd.Series(dtype=float)

def price_near(prices, date, window=5):
    for d in range(window + 1):
        for sign in ([0] if d == 0 else [1, -1]):
            t = date + pd.Timedelta(days=d * sign)
            if t in prices.index:
                v = prices[t]
                return float(v) if pd.notna(v) else np.nan
    return np.nan

def build_features(df):
    f, eps = df.copy(), 1e-9
    f["gross_margin"]      = f["gross_profit"]      / (f["revenue"].abs() + eps)
    f["operating_margin"]  = f["operating_income"]  / (f["revenue"].abs() + eps)
    f["net_margin"]        = f["net_income"]         / (f["revenue"].abs() + eps)
    f["fcf_margin"]        = f["free_cashflow"]      / (f["revenue"].abs() + eps)
    f["roe"]               = f["net_income"]         / (f["stockholders_equity"].abs() + eps)
    f["roa"]               = f["net_income"]         / (f["total_assets"].abs() + eps)
    f["debt_to_equity"]    = f["total_debt"]         / (f["stockholders_equity"].abs() + eps)
    f["debt_to_assets"]    = f["total_liabilities"]  / (f["total_assets"].abs() + eps)
    f["interest_coverage"] = f["operating_income"]   / (f["interest_expense"].abs() + eps)
    f["current_ratio"]     = f["current_assets"]     / (f["current_liabilities"].abs() + eps)
    f["cash_ratio"]        = f["cash"]               / (f["current_liabilities"].abs() + eps)
    f["earnings_quality"]  = f["operating_cashflow"] / (f["net_income"].abs() + eps)
    f["capex_intensity"]   = f["capex"].abs()         / (f["revenue"].abs() + eps)
    f["dividend_payout"]   = f["dividends_paid"].abs()/ (f["net_income"].abs() + eps)
    f["asset_turnover"]    = f["revenue"]             / (f["total_assets"].abs() + eps)
    for col in ["revenue","net_income","operating_income","free_cashflow","gross_profit"]:
        prev = f[col].shift(4)
        f[f"{col}_yoy"] = (f[col] - prev) / (prev.abs() + eps)
    for col in ["revenue","net_income","operating_margin","fcf_margin"]:
        prev = f[col].shift(1)
        f[f"{col}_qoq"] = (f[col] - prev) / (prev.abs() + eps)
    f["revenue_accel"]  = f["revenue_yoy"]    - f["revenue_yoy"].shift(1)
    f["earnings_accel"] = f["net_income_yoy"] - f["net_income_yoy"].shift(1)
    return f

FEATURE_COLS = [
    "gross_margin","operating_margin","net_margin","fcf_margin",
    "roe","roa","debt_to_equity","debt_to_assets","interest_coverage",
    "current_ratio","cash_ratio","earnings_quality","capex_intensity",
    "dividend_payout","asset_turnover",
    "revenue_yoy","net_income_yoy","operating_income_yoy",
    "free_cashflow_yoy","gross_profit_yoy",
    "revenue_qoq","net_income_qoq","operating_margin_qoq","fcf_margin_qoq",
    "revenue_accel","earnings_accel",
    "mom_1m","mom_3m","mom_6m",
    "price_to_52w_high","price_to_52w_low","volatility_3m",
]

def _bucket_return(ret):
    thresholds = [t / 100.0 for t in TARGET_CLASSES[1:]]
    for i in range(len(thresholds) - 1, -1, -1):
        if ret >= thresholds[i]: return i + 1
    return 0

def build_fundamental_dataset(tickers, horizon_days=None, force_rebuild=False, verbose=True):
    if horizon_days is None: horizon_days = CFG.fundamental.horizon_days
    cache = FUND_CACHE_PATH()
    if not force_rebuild and cache.exists():
        df = pd.read_parquet(cache)
        if verbose: print(f"[Fund] Loaded cache: {len(df)} rows, {df[\'ticker\'].nunique()} tickers")
        return df
    if verbose: print(f"[Fund] Building dataset — {len(tickers)} tickers...")
    all_rows = []
    for i, ticker in enumerate(tickers):
        if verbose: print(f"  [{i+1}/{len(tickers)}] {ticker}...", end=" ", flush=True)
        try:
            raw = fetch_quarterly(ticker)
            if raw.empty:
                if verbose: print("no data"); continue
            raw = build_features(raw)
            if len(raw) < CFG.fundamental.min_quarters:
                if verbose: print(f"only {len(raw)} quarters"); continue
            start  = (raw["report_date"].min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
            end    = (raw["report_date"].max() + pd.Timedelta(days=horizon_days+10)).strftime("%Y-%m-%d")
            prices = fetch_prices(ticker, start, end)
            if prices.empty:
                if verbose: print("no prices"); continue
            count = 0
            for _, row in raw.iterrows():
                rd   = pd.Timestamp(row["report_date"])
                p_in = price_near(prices, rd)
                if np.isnan(p_in) or p_in <= 0: continue
                for days, label in [(21,"mom_1m"),(63,"mom_3m"),(126,"mom_6m")]:
                    pp = price_near(prices, rd - pd.Timedelta(days=days))
                    row[label] = (p_in/pp-1) if (not np.isnan(pp) and pp>0) else np.nan
                hist = prices[(prices.index >= rd-pd.Timedelta(days=252)) & (prices.index<=rd)]
                if len(hist) >= 20:
                    row["price_to_52w_high"] = p_in / hist.max()
                    row["price_to_52w_low"]  = p_in / hist.min()
                    row["volatility_3m"]     = hist.tail(63).pct_change().std() * np.sqrt(252)
                else:
                    row["price_to_52w_high"] = row["price_to_52w_low"] = row["volatility_3m"] = np.nan
                p_out = price_near(prices, rd + pd.Timedelta(days=horizon_days))
                if not np.isnan(p_out) and p_out > 0:
                    row["label"]          = _bucket_return(p_out/p_in - 1)
                    row["forward_return"] = p_out/p_in - 1
                    row["price_entry"]    = p_in
                    all_rows.append(dict(row))
                    count += 1
            if verbose: print(f"OK ({count} quarters)")
        except Exception as e:
            if verbose: print(f"ERROR: {e}")
    if not all_rows: raise RuntimeError("[Fund] No data collected.")
    df = (pd.DataFrame(all_rows).dropna(subset=["label"])
            .sort_values("report_date").reset_index(drop=True))
    df["label"] = df["label"].astype(int)
    df = df[df["label"] < NUM_CLASSES].reset_index(drop=True)
    df.to_parquet(cache)
    if verbose:
        dist = df["label"].value_counts().sort_index().to_dict()
        print(f"\\n[Fund] Total: {len(df)} | {df[\'ticker\'].nunique()} tickers")
        print(f"       Classes: { {CLASS_LABELS[k]: v for k,v in dist.items()} }")
    return df

def train_fundamental_model(df, verbose=True):
    feats = [c for c in FEATURE_COLS if c in df.columns]
    med   = df[feats].median()
    X     = df[feats].replace([np.inf,-np.inf], np.nan).fillna(med)
    y     = df["label"].values.astype(int)
    N_CLS = int(y.max()) + 1
    if verbose:
        print(f"\\n[Fund] {len(X)} samples | {len(feats)} features | n_cls={N_CLS}")
    PARAMS = dict(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        reg_alpha=0.1, reg_lambda=1.0,
        objective="multi:softprob", num_class=N_CLS,
        random_state=42, verbosity=0, n_jobs=-1,
    )
    tscv       = TimeSeriesSplit(n_splits=CFG.fundamental.n_splits)
    scaler     = RobustScaler()
    oof_proba  = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    oof_labels = y.copy()
    fold_lls   = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr, yva = y[tr_idx],      y[va_idx]
        if len(np.unique(yva)) < 2: continue
        Xtr_s = scaler.fit_transform(Xtr)
        Xva_s = scaler.transform(Xva)
        model = xgb.XGBClassifier(**PARAMS)
        model.fit(Xtr_s, ytr)  # БЕЗ eval_set — фикс XGBoost num_class
        p = model.predict_proba(Xva_s).astype(np.float32)
        if p.shape[1] < NUM_CLASSES:
            full = np.zeros((len(p), NUM_CLASSES), dtype=np.float32)
            full[:, :p.shape[1]] = p; p = full
        oof_proba[va_idx] = p
        ll = log_loss(yva, p, labels=list(range(NUM_CLASSES)))
        fold_lls.append(ll)
        if verbose:
            print(f"    Fold {fold+1}  log-loss={ll:.4f}  acc={float((p.argmax(1)==yva).mean()):.4f}")
    if fold_lls and verbose:
        print(f"\\n  Mean log-loss: {float(np.mean(fold_lls)):.4f}")
    print("  Training final model...")
    X_s = scaler.fit_transform(X)
    final = xgb.XGBClassifier(**PARAMS)
    final.fit(X_s, y)
    return final, scaler, oof_proba, oof_labels

def save_fundamental_model(model, scaler, df, mean_ll=0.0):
    joblib.dump(model,  FUND_MODEL_PATH())
    joblib.dump(scaler, FUND_SCALER_PATH())
    feats = [c for c in FEATURE_COLS if c in df.columns]
    meta  = {
        "trained_at": datetime.now().isoformat(), "features": feats,
        "feature_medians": df[feats].median().to_dict(),
        "n_samples": int(len(df)), "n_tickers": int(df["ticker"].nunique()),
        "mean_log_loss": round(mean_ll, 4),
        "num_classes": NUM_CLASSES, "n_cls_in_data": int(df["label"].max()) + 1,
    }
    with open(FUND_META_PATH(), "w") as f: json.dump(meta, f, indent=2, default=str)
    print(f"[Fund] Saved → {_fund_dir()}/")

def load_fundamental_model():
    mp = FUND_MODEL_PATH()
    if not mp.exists(): raise FileNotFoundError(f"[Fund] No model at {mp}.")
    model  = joblib.load(mp)
    scaler = joblib.load(FUND_SCALER_PATH())
    with open(FUND_META_PATH()) as f: meta = json.load(f)
    print(f"[Fund] Loaded — {meta.get(\'trained_at\',\'?\')[:19]}")
    return model, scaler, meta

def predict_proba_fundamental(model, scaler, meta, df_input):
    feats = meta["features"]
    med   = pd.Series(meta["feature_medians"])
    X     = (df_input.reindex(columns=feats).replace([np.inf,-np.inf], np.nan).fillna(med))
    X_s   = scaler.transform(X)
    p     = model.predict_proba(X_s).astype(np.float32)
    if p.shape[1] < NUM_CLASSES:
        full = np.full((len(p), NUM_CLASSES), 1./NUM_CLASSES, dtype=np.float32)
        full[:, :p.shape[1]] = p; p = full
    return p

def generate_fundamental_oof(tickers, force_rebuild=False):
    df = build_fundamental_dataset(tickers, force_rebuild=force_rebuild)
    model, scaler, oof_proba, oof_labels = train_fundamental_model(df)
    save_fundamental_model(model, scaler, df)
    np.save(_fund_dir() / "fund_oof_proba.npy",  oof_proba)
    np.save(_fund_dir() / "fund_oof_labels.npy", oof_labels)
    return oof_proba, oof_labels
''')


# ═══════════════════════════════════════════════════════════════════
# FIX 3: config.py — min_quarters 8 → 4
# ═══════════════════════════════════════════════════════════════════
config_path = os.path.join(BASE, 'config.py')
with open(config_path) as f:
    content = f.read()

if 'min_quarters:   int   = 8' in content:
    content = content.replace('min_quarters:   int   = 8',
                              'min_quarters:   int   = 4')
    with open(config_path, 'w') as f:
        f.write(content)
    print("  ✓ config.py (min_quarters: 8 → 4)")
elif 'min_quarters:   int   = 4' in content:
    print("  ✓ config.py (min_quarters уже = 4, пропускаем)")
else:
    print("  ⚠ config.py — не найден паттерн min_quarters, проверь вручную")


# ═══════════════════════════════════════════════════════════════════
# FIX 4: Создать нужные папки
# ═══════════════════════════════════════════════════════════════════
for d in ['saved_models', 'data_cache', 'backtest_results',
          'models', 'data']:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

for d in [BASE, os.path.join(BASE,'models'), os.path.join(BASE,'data')]:
    init = os.path.join(d, '__init__.py')
    if not os.path.exists(init):
        open(init, 'w').close()

print("  ✓ Папки и __init__.py созданы")


# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("  Все фиксы применены успешно!")
print("  Теперь запускай:")
print("    python train_fundamental.py")
print("    python train_sector.py --all --start 2000-01-01")
print("="*50)
