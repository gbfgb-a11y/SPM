# Ensemble Stock Predictor — Полное руководство пользователя

## Содержание
1. [Что делает система](#1-что-делает-система)
2. [Как устроены модели](#2-как-устроены-модели)
3. [Установка](#3-установка)
4. [Первый запуск — пошагово](#4-первый-запуск--пошагово)
5. [Обучение по секторам](#5-обучение-по-секторам)
6. [Обучение одного тикера](#6-обучение-одного-тикера)
7. [Получение прогноза](#7-получение-прогноза)
8. [Бэктест](#8-бэктест)
9. [Где хранятся веса и данные](#9-где-хранятся-веса-и-данные)
10. [Оценка времени обучения](#10-оценка-времени-обучения)
11. [Настройка параметров](#11-настройка-параметров)
12. [Google Colab — запуск в облаке](#12-google-colab--запуск-в-облаке)
13. [Типичные ошибки и их решение](#13-типичные-ошибки-и-их-решение)
14. [Рабочий процесс на практике](#14-рабочий-процесс-на-практике)

---

## 1. Что делает система

Система предсказывает вероятность роста акции за **20 торговых дней (~1 месяц)**
после даты предсказания. Выход — 5 классов:

| Класс | Смысл |
|-------|-------|
| flat  | рост меньше 5% (или падение) |
| +5%   | рост от 5% до 10% |
| +10%  | рост от 10% до 15% |
| +15%  | рост от 15% до 20% |
| +20%+ | рост больше 20% |

На выходе — вероятности для каждого класса и сигнал: **BUY / HOLD / SELL**.

BUY срабатывает когда P(+10% и выше) ≥ 40% и P(flat) < 45%.
SELL срабатывает когда P(flat) ≥ 55%.
Остальное — HOLD.

---

## 2. Как устроены модели

Система состоит из 4 моделей, которые работают вместе:

```
Квартальный отчёт  →  [Модель 1: XGBoost]    →  P(flat/+5%/+10%/+15%/+20%) ──┐
60 дней OHLCV+инд. →  [Модель 2: BiLSTM]     →  P(flat/+5%/+10%/+15%/+20%) ──┤→ [Мета XGBoost] → Сигнал
30 дней новости    →  [Модель 3: LSTM+NLP]   →  P(flat/+5%/+10%/+15%/+20%) ──┘
```

**Модель 1 — Фундаментальный анализ** (`models/fundamental.py`)
Берёт последний квартальный финансовый отчёт: выручка, маржа, ROE, долг,
денежный поток, YoY и QoQ изменения — всего 31 признак.
Работает как мультиклассовый XGBoost. Обучается один раз на всех 125 тикерах
и потом используется для любого тикера.

**Модель 2 — Технический анализ** (`models/technical_lstm.py`)
Берёт последние 60 дневных свечей с ~25 фичами:
OHLCV, EMA(9/21/50), RSI, MACD, Bollinger Bands, ATR, OBV, MFI,
корреляция с SPY, VIX. Архитектура: стек BiLSTM + Temporal Attention.
Обучается в два этапа: сначала на всём секторе (20-30 акций),
потом файнтюнится на конкретном тикере.

**Модель 3 — Анализ новостей** (`models/news_lstm.py`)
Скачивает заголовки за 30 дней с Yahoo Finance RSS,
кодирует через SentenceTransformer (384-мерные эмбеддинги),
прогоняет через LSTM. Опциональная модель — если нет интернета
или новостей нет, система работает и без неё с uniform prior.

**Мета-модель** (`models/meta_model.py`)
XGBoost, который берёт выходы трёх моделей (15 вероятностей) плюс
энтропии (уверенность каждой модели) плюс консенсус — итого ~20 признаков.
Обучается на out-of-fold предсказаниях, чтобы не было утечки данных.
Именно он даёт финальный сигнал.

---

## 3. Установка

```bash
# Клонируй или скопируй папку stock_predictor
cd stock_predictor

# Установи зависимости (Python 3.9+)
pip install -r requirements.txt
```

Если хочешь GPU-ускорение (рекомендуется):
```bash
# Для CUDA 11.8
pip install tensorflow[and-cuda]

# Или через conda
conda install -c conda-forge cudatoolkit=11.8
pip install tensorflow
```

Проверка GPU:
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
# Если список не пустой — GPU работает
```

---

## 4. Первый запуск — пошагово

Полный путь от нуля до предсказания. Выбери вариант по времени:

### Вариант А — Быстрый старт (только технический анализ, ~30 мин CPU)

```bash
# Шаг 1: Обучить сектор в режиме debug (3 тикера, 30 эпох)
python train_sector.py --sector tech --debug

# Шаг 2: Обучить AAPL без фундаменталки и новостей
python train.py --ticker AAPL --skip-fundamental --skip-news

# Шаг 3: Получить прогноз
python inference.py --ticker AAPL --no-fundamental --no-news

# Шаг 4: Бэктест
python backtest.py --ticker AAPL --plot
```

### Вариант Б — Полный пайплайн (рекомендуется, overnight на CPU / 4-6 ч на GPU)

```bash
# Шаг 1: Фундаментальная модель (один раз для всех тикеров)
python train_fundamental.py
# Время: 20-40 мин (в основном скачивание данных)
# Результат: saved_models/fundamental/ — готово для любого тикера

# Шаг 2: Сектор-модели (один раз, потом только загружаются)
python train_sector.py --all --start 2000-01-01
# Время: 2-4 ч на GPU / 15-30 ч на CPU
# Результат: saved_models/tech/, saved_models/finance/, ...

# Шаг 3: Конкретный тикер
python train.py --ticker AAPL
# Время: 4-8 мин GPU / 25-40 мин CPU
# Результат: saved_models/AAPL/

# Шаг 4: Предсказание
python inference.py --ticker AAPL --verbose

# Шаг 5: Бэктест
python backtest.py --ticker AAPL --plot
```

---

## 5. Обучение по секторам

Сектор-модель обучается на всех акциях сектора вместе.
Это даёт модели понимание общих паттернов сектора —
например, все техно-компании реагируют похоже на рост ставок.

### Доступные секторы и тикеры

| Сектор | Тикеры |
|--------|--------|
| tech | AAPL MSFT NVDA GOOGL META ORCL IBM INTC AMD QCOM AVGO CRM ADBE TXN MU AMAT LRCX KLAC SNPS CDNS NFLX CSCO ACN NOW INTU PANW ANET FTNT MSI HPQ |
| finance | JPM BAC GS MS WFC C AXP BLK SCHW USB PNC COF TFC CB MMC MET PRU AFL TRV ICE CME SPGI MCO V MA |
| healthcare | JNJ PFE UNH ABBV MRK LLY TMO ABT BMY AMGN ISRG GILD VRTX REGN ZTS SYK BSX MDT EW CI HUM CVS MCK DHR BAX |
| energy | XOM CVX SLB COP EOG MPC OXY PSX VLO HAL BKR DVN FANG HES MRO APA OKE WMB KMI ET |
| consumer | AMZN TSLA HD NKE MCD SBUX TGT LOW KO PG WMT COST PM MO CL PEP MDLZ GIS K YUM CMG BKNG MAR HLT F |

### Команды

```bash
# Один сектор
python train_sector.py --sector tech

# Все 5 секторов
python train_sector.py --all

# С данными с 2000 года (рекомендуется — видит кризисы 2000 и 2008)
python train_sector.py --all --start 2000-01-01

# Пропустить уже обученные (удобно если прервалось)
python train_sector.py --all --skip-if-exists

# Debug-режим: 3 тикера, 30 эпох — для проверки что всё работает
python train_sector.py --sector tech --debug

# Обучить конкретный сектор за другой период
python train_sector.py --sector finance --start 2005-01-01 --end 2023-12-31
```

### Что сохраняется

```
saved_models/tech/
├── sector_model.keras   ← веса LSTM (основной файл)
├── sector_scaler.pkl    ← нормализатор (нужен для inference)
├── sector_meta.pkl      ← XGBoost мета-модель сектора
└── results.json         ← метрики: accuracy, log-loss, время обучения
```

Повторный запуск без `--skip-if-exists` перезапишет модель.

---

## 6. Обучение одного тикера

После того как сектор-модели обучены, для нового тикера нужно только:

```bash
python train.py --ticker AAPL
```

Это запускает 4 стадии:

**Stage 0** — загружает сектор-backbone (tech для AAPL).
Если backbone не обучен, предупреждает но продолжает.

**Stage 1** — берёт уже обученную фундаментальную модель
и считает вероятности по последнему отчёту AAPL.
Если фундаментальная не обучена — использует равномерный prior.

**Stage 2** — обучает BiLSTM на историческом OHLCV AAPL с 2000 года.
Если есть backbone — переносит его веса как отправную точку.
Генерирует OOF-предсказания для мета-модели.

**Stage 3** — обучает News LSTM на заголовках Yahoo Finance.
Если пропустить через `--skip-news` — работает с uniform prior.

**Stage 4** — обучает XGBoost мета-модель на выходах Stage 1-3.
Это финальная модель, которая выдаёт итоговый сигнал.

### Флаги

```bash
# Полный пайплайн (рекомендуется)
python train.py --ticker AAPL

# Без новостей (нет интернета или хочешь быстрее)
python train.py --ticker MSFT --skip-news

# Без фундаментальной (если не запускал train_fundamental.py)
python train.py --ticker JPM --skip-fundamental

# Без обеих дополнительных моделей (только технический анализ)
python train.py --ticker TSLA --skip-fundamental --skip-news

# Переобучить всё с нуля (игнорировать сохранённые веса)
python train.py --ticker AAPL --force-all

# Другой период данных
python train.py --ticker NVDA --start 2005-01-01

# Полный набор флагов
python train.py --ticker AAPL \
  --start 2000-01-01 \
  --end 2024-01-01 \
  --skip-news \
  --force-all
```

### Что сохраняется

```
saved_models/AAPL/
├── technical_best.keras    ← веса LSTM (лучший checkpoint по val_accuracy)
├── technical_scaler.pkl    ← нормализатор (критически важен для inference)
├── news_best.keras         ← веса News LSTM (если обучали)
├── meta.pkl                ← XGBoost мета-модель
└── results.json            ← итоговые метрики
```

Сохраняется только **лучший checkpoint** по validation accuracy
(через ModelCheckpoint). Если модель начала переобучаться —
автоматически возвращается к лучшей версии.

---

## 7. Получение прогноза

```bash
# Одна акция
python inference.py --ticker AAPL

# Несколько акций
python inference.py --ticker AAPL MSFT NVDA TSLA JPM GS

# С детализацией по каждой модели
python inference.py --ticker AAPL --verbose

# Без фундаментальной модели
python inference.py --ticker AAPL --no-fundamental

# Без новостей
python inference.py --ticker AAPL --no-news

# Только технический анализ
python inference.py --ticker AAPL --no-fundamental --no-news
```

### Пример вывода

```
────────────────────────────────────────────────────────
  🟢  AAPL  →  BUY  (conf: 61.4%)
────────────────────────────────────────────────────────
  flat          ████████                                 17.2%
  +5%           ██████                                   13.1%
  +10%          ████████████                             24.8%
  +15%          ████████████████                         29.3%
  +20%+         ██████████                               15.6%

  Per-model breakdown:
    fundamental  : flat:0.19  +5%:0.14  +10%:0.25  +15%:0.28  +20%+:0.14
    technical    : flat:0.16  +5%:0.12  +10%:0.24  +15%:0.31  +20%+:0.17
    news         : flat:0.20  +5%:0.15  +10%:0.22  +15%:0.27  +20%+:0.16
    ensemble     : flat:0.17  +5%:0.13  +10%:0.25  +15%:0.29  +20%+:0.16
```

### Из Python кода

```python
from inference import EnsemblePredictor

# Загрузить модели
predictor = EnsemblePredictor("AAPL", use_fundamental=True, use_news=True)

# Предсказание
result = predictor.predict()
print(result["signal"])       # "BUY" / "HOLD" / "SELL"
print(result["confidence"])   # 0.614
print(result["proba"])        # {"flat": 0.17, "+5%": 0.13, "+10%": 0.25, ...}

# С деталями по каждой модели
result = predictor.predict(return_all_probas=True)
print(result["model_probas"]["technical"])    # [0.16, 0.12, 0.24, 0.31, 0.17]
print(result["model_probas"]["fundamental"])  # [0.19, 0.14, 0.25, 0.28, 0.14]
print(result["model_probas"]["ensemble"])     # [0.17, 0.13, 0.25, 0.29, 0.16]
```

---

## 8. Бэктест

Бэктест работает по методу **walk-forward**:
- Обучает модель на 3 годах данных
- Тестирует на следующих 6 месяцах
- Сдвигается вперёд и повторяет

Это единственно честный способ тестировать стратегии на временных рядах —
модель никогда не видит будущее.

```bash
# Базовый запуск
python backtest.py --ticker AAPL

# С графиком (сохраняет backtest_results/AAPL_backtest.png)
python backtest.py --ticker AAPL --plot

# Несколько тикеров — сравнительная таблица
python backtest.py --ticker AAPL MSFT NVDA TSLA

# Настройка параметров
python backtest.py --ticker AAPL \
  --start 2015-01-01 \
  --train-years 3 \
  --test-months 6 \
  --capital 100000

# Начать с более ранней даты (увидит GFC 2008)
python backtest.py --ticker JPM --start 2007-01-01 --plot
```

### Что считается

| Метрика | Смысл |
|---------|-------|
| Total return | итоговая доходность стратегии |
| Benchmark return | buy-and-hold SPY за тот же период |
| Alpha | разница: стратегия минус SPY |
| Sharpe ratio | доходность / риск (>1.0 — хорошо, >1.5 — отлично) |
| Max drawdown | максимальная просадка от пика |
| Win rate | % прибыльных сделок |
| Profit factor | средний выигрыш / средний проигрыш |

### Комиссии и слиппедж

Уже включены в расчёт: 0.1% на вход + 0.1% на выход, плюс 0.1% слиппедж.
Это реалистичные параметры для Robinhood / IBKR.

Stop-loss: 8%, Take-profit: 20%, Timeout: 30 дней.
Все пороги настраиваются в `backtest.py` → класс `BacktestConfig`.

### Результаты сохраняются в `backtest_results/`

```
backtest_results/
├── AAPL_backtest.png    ← 4 графика: equity curve, drawdown, P&L, monthly heatmap
├── AAPL_metrics.json   ← все метрики в JSON
└── AAPL_trades.csv     ← каждая сделка: дата входа/выхода, P&L, причина выхода
```

---

## 9. Где хранятся веса и данные

### Веса моделей — `saved_models/`

```
saved_models/
│
├── tech/                         ← сектор-backbone (загружается при train.py)
│   ├── sector_model.keras        ← LSTM веса (самый важный файл)
│   ├── sector_scaler.pkl         ← нормализатор
│   ├── sector_meta.pkl           ← XGBoost
│   └── results.json
│
├── finance/   healthcare/   energy/   consumer/   (аналогично)
│
├── fundamental/                  ← фундаментальная модель (shared)
│   ├── fund_model.pkl            ← XGBoost
│   ├── fund_scaler.pkl
│   ├── fund_meta.json            ← список признаков, медианы, метрики
│   ├── fund_oof_proba.npy        ← OOF предсказания (нужны только для диагностики)
│   └── fund_oof_labels.npy
│
├── AAPL/                         ← per-ticker (создаётся при train.py --ticker AAPL)
│   ├── technical_best.keras      ← лучший checkpoint LSTM
│   ├── technical_scaler.pkl      ← ОБЯЗАТЕЛЬНО нужен для inference
│   ├── news_best.keras           ← если обучали с новостями
│   ├── meta.pkl                  ← финальная мета-модель
│   └── results.json
│
├── MSFT/   NVDA/   JPM/   ...   (аналогично для каждого тикера)
│
└── (папки logs/ с TensorBoard логами)
```

### Кэш данных — `data_cache/`

```
data_cache/
├── AAPL_ohlcv.parquet            ← исторические свечи (не скачиваются повторно)
├── SPY_ohlcv.parquet             ← SPY для корреляций
├── ^VIX_ohlcv.parquet            ← VIX
├── AAPL_scaler.pkl               ← (дублирует saved_models/AAPL/technical_scaler.pkl)
├── AAPL_embeddings.npy           ← кэш новостных эмбеддингов
├── AAPL_headlines_cache.json     ← кэш заголовков
└── fundamental_data.parquet      ← все квартальные отчёты (125 тикеров)
```

Кэш можно безопасно удалить — данные скачаются заново при следующем запуске.
Удалять `saved_models/` не нужно — там результаты обучения.

### Важно: не теряй `technical_scaler.pkl`

Скейлер обучается на train-данных конкретного тикера.
Без него предсказания будут неверными — модель получит ненормализованные данные.
Он автоматически сохраняется рядом с весами модели.

---

## 10. Оценка времени обучения

| Этап | CPU (~i7) | GPU (RTX 3080) | Google Colab T4 |
|------|-----------|----------------|-----------------|
| Фундаментальная модель | 25–45 мин | 25–45 мин | 20–35 мин |
| Один сектор (30 тикеров) | 3–6 часов | 25–45 мин | 40–70 мин |
| Все 5 секторов | 15–30 часов | 2–4 часа | 3–6 часов |
| Один тикер (train.py) | 25–40 мин | 4–8 мин | 8–15 мин |
| Inference (предсказание) | < 5 сек | < 2 сек | < 5 сек |

**Практический совет:** запускай `train_sector.py --all` на ночь.
Сектор-модели обучаются один раз — потом просто загружаются.
После этого новый тикер обучается за 5–40 минут.

**Debug-режим** для проверки что всё работает (3 тикера, 30 эпох, ~5 мин):
```bash
python train_sector.py --sector tech --debug
python train.py --ticker AAPL --skip-fundamental --skip-news
```

---

## 11. Настройка параметров

Все параметры в одном файле — `config.py`. Менять можно там:

```python
# ── Горизонт предсказания ──────────────────────────────────────────
CFG.technical.forward_days   = 20   # 20 торг. дней ≈ 1 месяц
CFG.fundamental.horizon_days = 28   # 28 кал. дней ≈ то же самое

# ── LSTM архитектура ───────────────────────────────────────────────
CFG.technical.lookback_days  = 60   # сколько дней в окне
CFG.technical.lstm_units     = [128, 64]   # размеры слоёв
CFG.technical.dense_units    = [64, 32]
CFG.technical.use_attention  = True        # temporal attention

# ── Регуляризация ──────────────────────────────────────────────────
CFG.technical.dropout            = 0.30
CFG.technical.recurrent_dropout  = 0.15

# ── Скорость обучения ──────────────────────────────────────────────
CFG.technical.epochs              = 100
CFG.technical.learning_rate       = 1e-3
CFG.technical.early_stop_patience = 20   # остановить если нет улучшения

# ── Мета-модель ────────────────────────────────────────────────────
CFG.meta.model_type = "xgboost"    # или "lightgbm"
CFG.meta.n_folds    = 5            # фолдов для OOF

# ── Новостная модель ───────────────────────────────────────────────
CFG.nlp.encoder       = "sentence_transformers"  # или "finbert"
CFG.nlp.news_lookback_days = 30    # дней новостей
```

### Пороги сигналов (в `models/meta_model.py`)

```python
engine = DecisionEngine(
    buy_min_proba   = 0.40,  # P(+10%+) чтобы выдать BUY
    bear_max_proba  = 0.45,  # P(flat) выше этого — не BUY даже при высоком upside
    sell_threshold  = 0.55,  # P(flat) выше этого — SELL
)
```

---

## 12. Google Colab — запуск в облаке

Если нет мощного GPU — Google Colab даёт T4 бесплатно.

```python
# В ячейке Colab:
!pip install -r requirements.txt

# Смонтируй Google Drive для сохранения весов
from google.colab import drive
drive.mount('/content/drive')

# Скопируй проект
import shutil
shutil.copytree('/content/stock_predictor', '/content/drive/MyDrive/stock_predictor')

# Запускай обучение
!cd /content/stock_predictor && python train_sector.py --sector tech
!cd /content/stock_predictor && python train.py --ticker AAPL --skip-news
```

Важно: Colab отключается через ~12 часов. Для длинного обучения используй:
```bash
# Пропускает уже обученные секторы при перезапуске
python train_sector.py --all --skip-if-exists
```

---

## 13. Типичные ошибки и их решение

**`FileNotFoundError: No technical model for AAPL`**
```bash
# Модель не обучена. Запусти:
python train.py --ticker AAPL
```

**`FileNotFoundError: No trained model at saved_models/tech/sector_model.keras`**
```bash
# Сектор не обучен. Запусти:
python train_sector.py --sector tech
# Или пропусти backbone:
python train.py --ticker AAPL --skip-fundamental --skip-news
```

**`ValueError: Not enough history for AAPL: 45 < 60`**
Недостаточно исторических данных. Тикер слишком молодой или
данные за указанный период не загрузились. Попробуй:
```bash
python train.py --ticker AAPL --start 2015-01-01
```

**`yfinance: No data found for ticker`**
Тикер не найден в Yahoo Finance. Проверь правильность написания.
Некоторые тикеры изменились (например, `FB` → `META`).

**CUDA Out of Memory**
Уменьши batch_size в `config.py`:
```python
CFG.technical.batch_size = 32  # вместо 64 или 128
```

**Медленное обучение на CPU**
Используй debug-режим для проверки, потом запусти полное обучение overnight:
```bash
python train_sector.py --sector tech --debug   # 5 минут
# Если всё ОК:
python train_sector.py --all &                  # в фоне overnight
```

---

## 14. Рабочий процесс на практике

### Первоначальная настройка (один раз)

```bash
# День 1 — запусти и уйди (overnight)
python train_fundamental.py         # 30-40 мин
python train_sector.py --all        # overnight на CPU / 3-4 ч на GPU
```

### Добавить новый тикер

```bash
# Если тикер есть в реестре секторов (125 штук) — одна команда:
python train.py --ticker NVDA

# Если тикер не в реестре — только технический анализ:
python train.py --ticker CUSTOM --skip-fundamental --skip-news
```

### Ежедневный workflow

```bash
# Получить сигналы по интересующим акциям
python inference.py --ticker AAPL MSFT NVDA TSLA JPM GS --verbose

# Результат сразу видно: BUY/HOLD/SELL с вероятностями
```

### Ежеквартально (после выхода отчётов)

```bash
# Обновить фундаментальную модель с новыми отчётами
python train_fundamental.py --force-rebuild

# Переобучить мета-модели для важных тикеров
python train.py --ticker AAPL --force-all
python train.py --ticker MSFT --force-all
```

### Мониторинг обучения через TensorBoard

```bash
# В отдельном терминале во время обучения:
tensorboard --logdir saved_models/
# Открыть в браузере: http://localhost:6006
# Видишь: loss, accuracy, learning rate по эпохам для каждой модели
```
