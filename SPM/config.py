"""
config.py — Central configuration for the ensemble stock predictor.
All hyperparameters, paths, and constants live here.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ─── Project root ─────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
MODELS_DIR = ROOT / "saved_models"
DATA_DIR   = ROOT / "data_cache"
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ─── Target classes ───────────────────────────────────────────────────────────
# Bucket 0 = flat/down (<+5%), 1 = +5–10%, 2 = +10–15%, 3 = +15–20%, 4 = +20%+
TARGET_CLASSES = [0, 5, 10, 15, 20]
NUM_CLASSES    = len(TARGET_CLASSES)   # 5
CLASS_LABELS   = ["flat", "+5%", "+10%", "+15%", "+20%+"]


@dataclass
class TechnicalModelConfig:
    # ── Data ──
    lookback_days: int   = 60    # candles fed into LSTM
    forward_days:  int   = 20    # prediction horizon (trading days)
    train_ratio:   float = 0.70
    val_ratio:     float = 0.15

    # ── Features ──
    use_ohlcv:        bool = True
    use_returns:      bool = True
    use_ema:          bool = True
    use_sma200:       bool = True
    use_vwap:         bool = True
    use_rsi:          bool = True
    use_macd:         bool = True
    use_stoch:        bool = True
    use_bbands:       bool = True
    use_atr:          bool = True
    use_hist_vol:     bool = True
    use_obv:          bool = True
    use_volume_ratio: bool = True
    use_mfi:          bool = True
    use_spy_corr:     bool = True
    use_vix:          bool = True

    # ── Architecture ──
    lstm_units:        List[int] = field(default_factory=lambda: [128, 64])
    dropout:           float     = 0.30
    recurrent_dropout: float     = 0.15
    dense_units:       List[int] = field(default_factory=lambda: [64, 32])
    use_attention:     bool      = True

    # ── Training ──
    epochs:               int   = 100
    batch_size:           int   = 64
    learning_rate:        float = 1e-3
    lr_patience:          int   = 10
    early_stop_patience:  int   = 20


@dataclass
class FundamentalModelConfig:
    # ── Data ──
    # Same horizon as technical model so labels are identical
    forward_days:   int   = 20          # trading days (~1 month)
    horizon_days:   int   = 28          # calendar days (≈ 20 trading days)
    n_splits:       int   = 5           # TimeSeriesSplit folds
    min_quarters:   int   = 4           # skip ticker if fewer quarters available

    # ── XGBoost params (multiclass) ──
    xgb_params: dict = field(default_factory=lambda: dict(
        n_estimators       = 400,
        max_depth          = 4,
        learning_rate      = 0.05,
        subsample          = 0.8,
        colsample_bytree   = 0.8,
        min_child_weight   = 5,
        reg_alpha          = 0.1,
        reg_lambda         = 1.0,
        objective          = "multi:softprob",
        num_class          = NUM_CLASSES,
        eval_metric        = "mlogloss",
        early_stopping_rounds = 30,
        random_state       = 42,
        verbosity          = 0,
        n_jobs             = -1,
    ))

    # ── Paths ──
    model_dir:   str = str(MODELS_DIR / "fundamental")
    cache_file:  str = str(DATA_DIR   / "fundamental_data.parquet")


@dataclass
class NLPModelConfig:
    news_lookback_days:  int   = 30
    max_articles_per_day: int  = 10
    embedding_dim:       int   = 384
    encoder:             str   = "sentence_transformers"
    st_model_name:       str   = "all-MiniLM-L6-v2"
    lstm_units:   List[int]    = field(default_factory=lambda: [128, 64])
    dropout:             float = 0.35
    dense_units:  List[int]    = field(default_factory=lambda: [64])
    epochs:              int   = 80
    batch_size:          int   = 32
    learning_rate:       float = 5e-4
    early_stop_patience: int   = 15


@dataclass
class MetaModelConfig:
    model_type:   str  = "xgboost"
    n_folds:      int  = 5
    output_proba: bool = True

    xgb_params: dict = field(default_factory=lambda: dict(
        n_estimators     = 500,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 3,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        objective        = "multi:softprob",
        num_class        = NUM_CLASSES,
        eval_metric      = "mlogloss",
        random_state     = 42,
        n_jobs           = -1,
    ))

    lgb_params: dict = field(default_factory=lambda: dict(
        n_estimators     = 500,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 3,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        objective        = "multiclass",
        num_class        = NUM_CLASSES,
        metric           = "multi_logloss",
        verbose          = -1,
        random_state     = 42,
        n_jobs           = -1,
    ))


@dataclass
class Config:
    technical:   TechnicalModelConfig   = field(default_factory=TechnicalModelConfig)
    fundamental: FundamentalModelConfig = field(default_factory=FundamentalModelConfig)
    nlp:         NLPModelConfig         = field(default_factory=NLPModelConfig)
    meta:        MetaModelConfig        = field(default_factory=MetaModelConfig)
    seed:        int  = 42
    verbose:     bool = True


CFG = Config()
