# Полное руководство — Ensemble Stock Predictor

## Структура директорий

```
stock_predictor/
├── config.py                  # все гиперпараметры
├── train_fundamental.py       # обучение Модели 1 (единожды для всех тикеров)
├── train_sector.py            # обучение Модели 2 backbone по секторам
├── train.py                   # главный оркестратор (финетюн + мета)
├── inference.py               # живые предсказания
├── backtest.py                # walk-forward бэктест
│
├── data/
│   ├── pipeline.py            # OHLCV + технические фичи
│   └── sectors.py             # реестр 125 тикеров по 5 секторам
│
└── models/
    ├── fundamental.py         # Модель 1: XGBoost на фин.отчётах
    ├── technical_lstm.py      # Модель 2: BiLSTM + Attention
    ├── news_lstm.py           # Модель 3: SentenceTransformer + LSTM
    └── meta_model.py          # Модель 4: XGBoost стекинг + DecisionEngine
```

После обучения `saved_models/` выглядит так:
```
saved_models/
├── tech/              ← сектор-модели (backbone)
│   ├── sector_model.keras
│   ├── sector_scaler.pkl
│   ├── sector_meta.pkl
│   └── results.json
├── finance/ ...
├── healthcare/ ...
├── energy/ ...
├── consumer/ ...
├── fundamental/       ← Модель 1 (shared, обучается один раз)
│   ├── fund_model.pkl
│   ├── fund_scaler.pkl
│   ├── fund_meta.json
│   ├── fund_oof_proba.npy
│   └── fund_oof_labels.npy
├── AAPL/              ← per-ticker (технический LSTM + мета)
│   ├── technical_best.keras
│   ├── technical_scaler.pkl
│   ├── news_best.keras        (если обучали с новостями)
│   ├── meta.pkl
│   └── results.json
├── MSFT/ ...
└── NVDA/ ...
```

---

## Рекомендуемый порядок запуска

### Шаг 1 — Фундаментальная модель (один раз для всех)
```bash
python train_fundamental.py
# Скачивает квартальные отчёты для 125 тикеров
# Обучает multiclass XGBoost
# Время: ~20-40 минут (в основном на скачивание данных)
```

### Шаг 2 — Сектор-модели (один раз, потом используются как backbone)
```bash
# Все 5 секторов (запускай на ночь)
python train_sector.py --all --start 2000-01-01

# Или по одному
python train_sector.py --sector tech
python train_sector.py --sector finance
python train_sector.py --sector healthcare
python train_sector.py --sector energy
python train_sector.py --sector consumer

# Быстрый тест (3 тикера, 30 эпох)
python train_sector.py --sector tech --debug
```

### Шаг 3 — Полный пайплайн для конкретного тикера
```bash
python train.py --ticker AAPL

# Без новостной модели (быстрее)
python train.py --ticker AAPL --skip-news

# Без фундаментальной (если не запускал Шаг 1)
python train.py --ticker AAPL --skip-fundamental

# Переобучить всё с нуля
python train.py --ticker AAPL --force-all
```

---

## Прогноз

```bash
# Одна акция
python inference.py --ticker AAPL

# Несколько
python inference.py --ticker AAPL MSFT NVDA TSLA JPM

# Детализация по моделям
python inference.py --ticker AAPL --verbose

# Без фундаментальной и новостной
python inference.py --ticker AAPL --no-fundamental --no-news
```

Пример вывода:
```
────────────────────────────────────────────────────
  🟢  AAPL  →  BUY  (conf: 58.3%)
────────────────────────────────────────────────────
  flat          ██████                               19.2%
  +5%           ████                                 12.7%
  +10%          ████████                             22.9%
  +15%          ████████████                         28.4%
  +20%+         ██████                               16.8%

  Per-model breakdown:
    fundamental  : flat:0.21  +5%:0.15  +10%:0.24  +15%:0.26  +20%+:0.14
    technical    : flat:0.18  +5%:0.11  +10%:0.23  +15%:0.31  +20%+:0.17
    news         : flat:0.22  +5%:0.14  +10%:0.21  +15%:0.27  +20%+:0.16
    ensemble     : flat:0.19  +5%:0.13  +10%:0.23  +15%:0.28  +20%+:0.17
```

---

## Бэктест

```bash
# Одна акция
python backtest.py --ticker AAPL --plot

# Несколько (сравнительная таблица)
python backtest.py --ticker AAPL MSFT NVDA --plot

# Настройки
python backtest.py --ticker AAPL \
  --start 2015-01-01 \
  --train-years 3 \
  --test-months 6 \
  --capital 100000
```

Результаты сохраняются в `backtest_results/`:
- `AAPL_backtest.png`  — equity curve, drawdown, P&L, monthly heatmap
- `AAPL_metrics.json` — Sharpe, max DD, win rate, profit factor
- `AAPL_trades.csv`   — все сделки

---

## TensorBoard

```bash
tensorboard --logdir saved_models/
# Открыть: http://localhost:6006
```

---

## Настройка через config.py

```python
# Горизонт предсказания (торговых дней)
CFG.technical.forward_days  = 20    # ≈ 1 месяц
CFG.fundamental.horizon_days = 28   # ≈ то же в календарных днях

# Длина окна LSTM
CFG.technical.lookback_days = 60

# Архитектура
CFG.technical.lstm_units = [128, 64]
CFG.technical.use_attention = True

# Мета-модель
CFG.meta.model_type = "xgboost"     # или "lightgbm"

# Новостной энкодер
CFG.nlp.encoder = "sentence_transformers"  # или "finbert"
```

---

## Быстрый старт (минимальный путь)

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Обучить сектор и тикер (без фундаменталки и новостей)
python train_sector.py --sector tech --debug          # ~5 мин
python train.py --ticker AAPL --skip-fundamental --skip-news  # ~15 мин GPU

# 3. Предсказание
python inference.py --ticker AAPL --no-fundamental --no-news

# 4. Бэктест
python backtest.py --ticker AAPL --plot
```
