"""
data/sectors.py — Sector registry with 125 large-cap S&P500 tickers.

5 sectors × 20-30 tickers each.
Model saved per sector: saved_models/{sector}/sector_model.keras
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from config import CFG, DATA_DIR, MODELS_DIR


# ─── Sector registry ──────────────────────────────────────────────────────────

SECTORS: Dict[str, List[str]] = {
    "tech": [
        "AAPL", "MSFT", "NVDA", "GOOGL", "META",
        "ORCL", "IBM",  "INTC", "AMD",   "QCOM",
        "AVGO", "CRM",  "ADBE", "TXN",   "MU",
        "AMAT", "LRCX", "KLAC", "SNPS",  "CDNS",
        "NFLX", "CSCO", "ACN",  "NOW",   "INTU",
        "PANW", "ANET", "FTNT", "MSI",   "HPQ",
    ],
    "finance": [
        "JPM",  "BAC",  "GS",   "MS",   "WFC",
        "C",    "AXP",  "BLK",  "SCHW", "USB",
        "PNC",  "COF",  "TFC",  "CB",   "MMC",
        "MET",  "PRU",  "AFL",  "TRV",  "ICE",
        "CME",  "SPGI", "MCO",  "V",    "MA",
    ],
    "healthcare": [
        "JNJ",  "PFE",  "UNH",  "ABBV", "MRK",
        "LLY",  "TMO",  "ABT",  "BMY",  "AMGN",
        "ISRG", "GILD", "VRTX", "REGN", "ZTS",
        "SYK",  "BSX",  "MDT",  "EW",   "CI",
        "HUM",  "CVS",  "MCK",  "DHR",  "BAX",
    ],
    "energy": [
        "XOM",  "CVX",  "SLB",  "COP",  "EOG",
        "MPC",  "OXY",  "PSX",  "VLO",  "HAL",
        "BKR",  "DVN",  "FANG", "HES",  "MRO",
        "APA",  "OKE",  "WMB",  "KMI",  "ET",
    ],
    "consumer": [
        "AMZN", "TSLA", "HD",   "NKE",  "MCD",
        "SBUX", "TGT",  "LOW",  "KO",   "PG",
        "WMT",  "COST", "PM",   "MO",   "CL",
        "PEP",  "MDLZ", "GIS",  "K",    "YUM",
        "CMG",  "BKNG", "MAR",  "HLT",  "F",
    ],
}

TICKER_TO_SECTOR: Dict[str, str] = {
    t: s for s, tickers in SECTORS.items() for t in tickers
}

ALL_TICKERS: List[str] = [t for tickers in SECTORS.values() for t in tickers]


# ─── Per-sector paths (saved_models/{sector}/) ───────────────────────────────

def sector_model_dir(sector: str) -> Path:
    d = MODELS_DIR / sector.lower()
    d.mkdir(parents=True, exist_ok=True)
    return d

def sector_model_path(sector: str) -> Path:
    return sector_model_dir(sector) / "sector_model.keras"

def sector_scaler_path(sector: str) -> Path:
    return sector_model_dir(sector) / "sector_scaler.pkl"

def sector_meta_path(sector: str) -> Path:
    return sector_model_dir(sector) / "sector_meta.pkl"

def sector_results_path(sector: str) -> Path:
    return sector_model_dir(sector) / "results.json"


# ─── Recency weighting ────────────────────────────────────────────────────────

def compute_time_weights(
    dates: pd.DatetimeIndex,
    halflife_years: float = 5.0,
    min_weight: float = 0.15,
) -> np.ndarray:
    """
    Exponential decay: weight=1.0 for today, halves every halflife_years.
    Clipped at min_weight so 2000-era data still contributes (crises matter).
    Normalised to mean=1.0 so it does not distort effective batch size.
    """
    latest        = dates.max()
    days_ago      = (latest - dates).days.values.astype(np.float32)
    halflife_days = halflife_years * 365.25
    weights       = np.exp(-np.log(2) * days_ago / halflife_days)
    weights       = np.clip(weights, min_weight, 1.0)
    weights       = weights / weights.mean()
    return weights.astype(np.float32)


# ─── Dataset dataclass ───────────────────────────────────────────────────────

@dataclass
class SectorDataset:
    X:       np.ndarray   # (N, lookback, n_features)
    y:       np.ndarray   # (N,)
    weights: np.ndarray   # (N,) recency weights
    dates:   np.ndarray   # (N,) window end-dates
    tickers: np.ndarray   # (N,) str ticker per window
    n_features: int = 0

    def __post_init__(self):
        self.n_features = self.X.shape[2] if len(self.X) else 0

    def split(
        self,
        train_ratio: float = 0.70,
        val_ratio:   float = 0.15,
    ) -> Dict[str, np.ndarray]:
        """Time-ordered global split across all tickers."""
        order = np.argsort(self.dates)
        X = self.X[order]; y = self.y[order]; w = self.weights[order]
        n  = len(X)
        i1 = int(n * train_ratio)
        i2 = int(n * (train_ratio + val_ratio))
        return {
            "X_train": X[:i1],   "y_train": y[:i1],   "w_train": w[:i1],
            "X_val":   X[i1:i2], "y_val":   y[i1:i2], "w_val":   w[i1:i2],
            "X_test":  X[i2:],   "y_test":  y[i2:],   "w_test":  w[i2:],
        }

    @property
    def class_distribution(self) -> Dict[int, int]:
        vals, counts = np.unique(self.y, return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, counts)}


# ─── Builder ─────────────────────────────────────────────────────────────────

def build_sector_dataset(
    sector: str,
    start: str = "2000-01-01",
    end:   Optional[str] = None,
    cfg=None,
    halflife_years: float = 5.0,
    min_data_years: float = 1.5,
    verbose: bool = True,
) -> SectorDataset:
    """
    Download, compute features, label and window all tickers in the sector.
    Concatenates everything into one SectorDataset.

    Tickers with < min_data_years of history are silently skipped
    (handles META/GOOGL/TSLA that did not exist in 2000).
    """
    from data.pipeline import (
        download_ohlcv, download_market_context,
        compute_features, make_labels, build_windows,
    )
    if cfg is None:
        cfg = CFG.technical

    tickers = SECTORS.get(sector.lower())
    if not tickers:
        raise ValueError(f"Unknown sector '{sector}'. Options: {list(SECTORS)}")

    if verbose:
        print(f"\n[{sector.upper()}] Building dataset — {len(tickers)} tickers "
              f"| {start} → {end or 'today'}")

    ctx = download_market_context(start=start, end=end)

    all_X, all_y, all_w, all_dates, all_tickers_list = [], [], [], [], []
    ok, skipped = 0, []

    for ticker in tickers:
        try:
            df    = download_ohlcv(ticker, start=start, end=end)
            years = (df.index[-1] - df.index[0]).days / 365.25
            if years < min_data_years:
                skipped.append(f"{ticker}({years:.1f}y)")
                continue

            features = compute_features(df, ctx, cfg)
            labels   = make_labels(df["close"], cfg.forward_days)
            combined = features.join(labels.rename("label")).dropna()
            feat     = combined.drop(columns=["label"])
            lbl      = combined["label"].astype(int)

            X, y = build_windows(feat, lbl, cfg.lookback_days)
            if len(X) < 100:
                skipped.append(f"{ticker}({len(X)}wins)")
                continue

            win_dates = lbl.index[cfg.lookback_days:].values[-len(X):]
            weights   = compute_time_weights(
                pd.DatetimeIndex(win_dates), halflife_years
            )

            all_X.append(X);               all_y.append(y)
            all_w.append(weights);          all_dates.append(win_dates)
            all_tickers_list.extend([ticker] * len(X))
            ok += 1

            if verbose:
                print(f"  + {ticker:<5}  {len(X):>6,} windows  "
                      f"{years:.1f}y  "
                      f"[{lbl.index[0].date()} – {lbl.index[-1].date()}]")

        except Exception as e:
            skipped.append(f"{ticker}(err)")
            if verbose:
                print(f"  - {ticker:<5}  SKIP: {e}")

    if not all_X:
        raise RuntimeError(f"No usable data for sector '{sector}'")

    if skipped and verbose:
        print(f"\n  Skipped ({len(skipped)}): {', '.join(skipped)}")

    ds = SectorDataset(
        X=np.concatenate(all_X),
        y=np.concatenate(all_y),
        weights=np.concatenate(all_w),
        dates=np.concatenate(all_dates),
        tickers=np.array(all_tickers_list),
    )

    if verbose:
        dist   = ds.class_distribution
        labels = ["flat", "+5%", "+10%", "+15%", "+20%+"]
        print(f"\n  [{sector.upper()}] {len(ds.X):,} total windows "
              f"from {ok} tickers | {ds.n_features} features")
        print(f"  Class dist: { {labels[k]: v for k, v in dist.items()} }\n")

    return ds
