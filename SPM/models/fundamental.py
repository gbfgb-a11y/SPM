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
        if verbose: print(f"[Fund] Loaded cache: {len(df)} rows, {df['ticker'].nunique()} tickers")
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
        print(f"\n[Fund] Total: {len(df)} | {df['ticker'].nunique()} tickers")
        print(f"       Classes: { {CLASS_LABELS[k]: v for k,v in dist.items()} }")
    return df

def train_fundamental_model(df, verbose=True):
    feats = [c for c in FEATURE_COLS if c in df.columns]
    med   = df[feats].median()
    X     = df[feats].replace([np.inf,-np.inf], np.nan).fillna(med)
    y     = df["label"].values.astype(int)
    N_CLS = int(y.max()) + 1
    if verbose:
        print(f"\n[Fund] {len(X)} samples | {len(feats)} features | n_cls={N_CLS}")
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
        print(f"\n  Mean log-loss: {float(np.mean(fold_lls)):.4f}")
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
    print(f"[Fund] Loaded — {meta.get('trained_at','?')[:19]}")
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
