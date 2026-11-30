"""
menu.py — Интерактивное меню для Ensemble Stock Predictor.
Запуск: python menu.py
"""
from __future__ import annotations
import os
import sys
import subprocess
import json
from pathlib import Path

# ─── Корень проекта всегда в sys.path ─────────────────────────────────────────
BASE = Path(__file__).resolve().parent
os.chdir(BASE)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

# ─── Цвета ────────────────────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m";  BOLD  = "\033[1m";  DIM   = "\033[2m"
    GREEN  = "\033[92m"; YELLOW= "\033[93m"; RED   = "\033[91m"
    BLUE   = "\033[94m"; CYAN  = "\033[96m"; WHITE = "\033[97m"
    GRAY   = "\033[90m"

if sys.platform == "win32":
    os.system("color")
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(
            ctypes.windll.kernel32.GetStdHandle(-11), 7)
    except Exception:
        for a in [x for x in vars(C) if not x.startswith("_")]:
            setattr(C, a, "")

# ─── Helpers ──────────────────────────────────────────────────────────────────
def clear():
    os.system("cls" if sys.platform == "win32" else "clear")

def run(cmd: str, pause_after: bool = True):
    print(f"\n{C.DIM}> {cmd}{C.RESET}\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BASE)          # ← ключевой фикс
    subprocess.run(cmd, shell=True, cwd=str(BASE), env=env)
    if pause_after:
        input(f"\n{C.GRAY}Нажми Enter чтобы вернуться в меню...{C.RESET}")

def ask(prompt: str, default: str = "") -> str:
    val = input(f"{C.CYAN}{prompt}{C.RESET}"
                + (f" [{default}]" if default else "") + ": ").strip()
    return val or default

def choose(prompt: str, options: list, default: int = 0) -> int:
    for i, opt in enumerate(options):
        marker = f"{C.GREEN}>" if i == default else " "
        print(f"  {marker} {C.BOLD}{i+1}{C.RESET}. {opt}")
    while True:
        val = input(f"\n{C.CYAN}{prompt}{C.RESET} [1-{len(options)}]: ").strip()
        if not val:
            return default
        if val.isdigit() and 1 <= int(val) <= len(options):
            return int(val) - 1
        print(f"{C.RED}  Введи число от 1 до {len(options)}{C.RESET}")

def header(title: str):
    clear()
    w = 56
    print(f"\n{C.BOLD}{C.BLUE}{'='*w}{C.RESET}")
    print(f"{C.BOLD}{C.WHITE}  {title}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'='*w}{C.RESET}\n")

def status_line(label, path, ok="готово", no="не обучено"):
    e = path.exists()
    i = f"{C.GREEN}✓{C.RESET}" if e else f"{C.YELLOW}–{C.RESET}"
    m = f"{C.GREEN}{ok}{C.RESET}" if e else f"{C.GRAY}{no}{C.RESET}"
    print(f"  {i}  {label:<22} {m}")

# ─── Секции ───────────────────────────────────────────────────────────────────
def show_status():
    header("Статус моделей")
    models = BASE / "saved_models"
    print(f"{C.BOLD}  Фундаментальная модель:{C.RESET}")
    status_line("fundamental", models / "fundamental" / "fund_model.pkl")
    print(f"\n{C.BOLD}  Сектор-модели:{C.RESET}")
    for s in ["tech","finance","healthcare","energy","consumer"]:
        status_line(s, models / s / "sector_model.keras")
    ticker_dirs = [d for d in models.iterdir()
                   if d.is_dir()
                   and d.name not in {"tech","finance","healthcare","energy","consumer","fundamental"}
                   and not d.name.startswith(".")
                   and (d / "meta.pkl").exists()] if models.exists() else []
    if ticker_dirs:
        print(f"\n{C.BOLD}  Обученные тикеры ({len(ticker_dirs)}):{C.RESET}")
        names = sorted(d.name for d in ticker_dirs)
        for i in range(0, len(names), 8):
            print("    " + "  ".join(f"{C.GREEN}{t}{C.RESET}" for t in names[i:i+8]))
    else:
        print(f"\n{C.GRAY}  Тикеры ещё не обучены.{C.RESET}")
    result_files = list(models.rglob("results.json")) if models.exists() else []
    if result_files:
        print(f"\n{C.BOLD}  Последние результаты:{C.RESET}")
        for rf in sorted(result_files)[-5:]:
            try:
                r    = json.load(open(rf))
                name = rf.parent.name
                acc  = r.get("test_accuracy", "?")
                ll   = r.get("test_log_loss",  "?")
                if isinstance(acc, float): acc = f"{acc:.4f}"
                if isinstance(ll,  float): ll  = f"{ll:.4f}"
                print(f"    {C.CYAN}{name:<12}{C.RESET}  acc={acc}  log-loss={ll}")
            except Exception:
                pass
    input(f"\n{C.GRAY}Нажми Enter...{C.RESET}")


def menu_train_fundamental():
    header("Обучение — Фундаментальная модель")
    print("  Скачивает квартальные отчёты для 125 тикеров")
    print("  и обучает XGBoost. Время: ~30-40 минут.\n")
    force = ask("Пересобрать данные заново? (y/n)", "n").lower() == "y"
    flag  = " --force-rebuild" if force else ""
    print(f"\n{C.YELLOW}  Запускаю обучение...{C.RESET}")
    run(f"python train_fundamental.py{flag}")


def menu_train_sector():
    header("Обучение — Сектор-модели")
    SECTORS = ["tech","finance","healthcare","energy","consumer","Все секторы"]
    print("  Выбери сектор:\n")
    idx    = choose("Сектор", SECTORS, default=0)
    sector = SECTORS[idx]
    print()
    start = ask("Начальная дата данных", "2000-01-01")
    debug = ask("Debug-режим? (y/n)", "n").lower() == "y"
    skip  = ask("Пропустить уже обученные? (y/n)", "y").lower() == "y"
    df    = " --debug"          if debug else ""
    sf    = " --skip-if-exists" if skip  else ""
    cmd   = (f"python train_sector.py --all --start {start}{df}{sf}"
             if sector == "Все секторы"
             else f"python train_sector.py --sector {sector} --start {start}{df}{sf}")
    print(f"\n{C.YELLOW}  Запускаю обучение...{C.RESET}")
    run(cmd)


def menu_train_ticker():
    header("Обучение — Один тикер")
    ticker = ask("Тикер акции (например AAPL)").upper()
    if not ticker:
        print(f"{C.RED}  Тикер не введён{C.RESET}"); input(); return
    start     = ask("Начальная дата", "2000-01-01")
    skip_fund = ask("Пропустить фундаментальную? (y/n)", "n").lower() == "y"
    skip_news = ask("Пропустить новостную? (y/n)",       "y").lower() == "y"
    force     = ask("Переобучить с нуля? (y/n)",         "n").lower() == "y"
    flags = f" --start {start}"
    if skip_fund: flags += " --skip-fundamental"
    if skip_news: flags += " --skip-news"
    if force:     flags += " --force-all"
    run(f"python train.py --ticker {ticker}{flags}")


def menu_predict():
    header("Предсказание")
    tickers_input = ask("Тикер(ы) через пробел (например AAPL MSFT NVDA)")
    if not tickers_input:
        print(f"{C.RED}  Тикеры не введены{C.RESET}"); input(); return
    tickers = " ".join(t.upper() for t in tickers_input.split())
    verbose = ask("Детализация по моделям? (y/n)", "y").lower() == "y"
    no_fund = ask("Без фундаментальной? (y/n)",    "n").lower() == "y"
    no_news = ask("Без новостной? (y/n)",           "y").lower() == "y"
    flags = ""
    if verbose: flags += " --verbose"
    if no_fund: flags += " --no-fundamental"
    if no_news: flags += " --no-news"
    run(f"python inference.py --ticker {tickers}{flags}")


def menu_backtest():
    header("Бэктест")
    tickers_input = ask("Тикер(ы) через пробел (например AAPL MSFT)")
    if not tickers_input:
        print(f"{C.RED}  Тикеры не введены{C.RESET}"); input(); return
    tickers     = " ".join(t.upper() for t in tickers_input.split())
    start       = ask("Начало бэктеста",          "2015-01-01")
    train_years = ask("Лет в обучающем окне",     "3")
    test_months = ask("Месяцев в тестовом окне",  "6")
    capital     = ask("Начальный капитал ($)",     "100000")
    plot        = ask("Сохранить график? (y/n)",   "y").lower() == "y"
    flags = (f" --start {start}"
             f" --train-years {train_years}"
             f" --test-months {test_months}"
             f" --capital {capital}")
    if plot: flags += " --plot"
    run(f"python backtest.py --ticker {tickers}{flags}")
    if plot:
        results_dir = BASE / "backtest_results"
        pngs = list(results_dir.glob("*.png")) if results_dir.exists() else []
        if pngs:
            print(f"\n{C.GREEN}  Графики сохранены:{C.RESET}")
            for p in sorted(pngs):
                print(f"    {p}")
            if sys.platform == "win32":
                os.startfile(results_dir)
            elif sys.platform == "darwin":
                subprocess.run(["open", str(results_dir)])
            else:
                subprocess.run(["xdg-open", str(results_dir)])


def menu_apply_fixes():
    header("Применить исправления")
    print("  Обновляет pipeline.py, fundamental.py и config.py\n")
    if ask("Продолжить? (y/n)", "y").lower() == "y":
        run("python apply_fixes.py")


def menu_settings():
    header("Настройки")
    try:
        import importlib
        import config as cfg
        importlib.reload(cfg)
        params = [
            ("forward_days",          cfg.CFG.technical.forward_days,    "дней (горизонт)"),
            ("lookback_days",         cfg.CFG.technical.lookback_days,   "дней (окно LSTM)"),
            ("lstm_units",            cfg.CFG.technical.lstm_units,      "слои LSTM"),
            ("dropout",               cfg.CFG.technical.dropout,         "регуляризация"),
            ("epochs",                cfg.CFG.technical.epochs,          "макс. эпох"),
            ("batch_size",            cfg.CFG.technical.batch_size,      "размер батча"),
            ("learning_rate",         cfg.CFG.technical.learning_rate,   "скорость обучения"),
            ("meta model_type",       cfg.CFG.meta.model_type,           "xgboost / lightgbm"),
            ("fund min_quarters",     cfg.CFG.fundamental.min_quarters,  "мин. кварталов"),
        ]
        for name, val, desc in params:
            print(f"  {C.CYAN}{name:<26}{C.RESET} {C.BOLD}{str(val):<12}{C.RESET} "
                  f"{C.GRAY}{desc}{C.RESET}")
    except Exception as e:
        print(f"{C.RED}  Ошибка загрузки config: {e}{C.RESET}")
    print(f"\n  {C.GRAY}Для изменения открой config.py в редакторе.{C.RESET}")
    input(f"\n{C.GRAY}Нажми Enter...{C.RESET}")


# ─── Главное меню ─────────────────────────────────────────────────────────────
MENU_ITEMS = [
    ("Статус моделей",                    show_status),
    ("Обучить — фундаментальная модель",  menu_train_fundamental),
    ("Обучить — сектор-модели",           menu_train_sector),
    ("Обучить — один тикер",              menu_train_ticker),
    ("Предсказание",                      menu_predict),
    ("Бэктест",                           menu_backtest),
    ("Применить исправления",             menu_apply_fixes),
    ("Настройки",                         menu_settings),
    ("Выход",                             None),
]


def main():
    while True:
        header("Ensemble Stock Predictor")
        models_dir = BASE / "saved_models"
        trained_sectors = sum(
            1 for s in ["tech","finance","healthcare","energy","consumer"]
            if (models_dir / s / "sector_model.keras").exists()
        ) if models_dir.exists() else 0
        trained_tickers = sum(
            1 for d in models_dir.iterdir()
            if d.is_dir()
            and d.name not in {"tech","finance","healthcare","energy","consumer","fundamental"}
            and (d / "meta.pkl").exists()
        ) if models_dir.exists() else 0
        fund_ok = (models_dir / "fundamental" / "fund_model.pkl").exists() \
                  if models_dir.exists() else False

        fund_str = (f"{C.GREEN}готова{C.RESET}" if fund_ok
                    else f"{C.YELLOW}не обучена{C.RESET}")
        print(f"  {C.GRAY}Фундаментальная: {fund_str}{C.GRAY}  |  "
              f"Секторов: {C.WHITE}{trained_sectors}{C.RESET}{C.GRAY}/5  |  "
              f"Тикеров: {C.WHITE}{trained_tickers}{C.RESET}\n")

        for i, (label, _) in enumerate(MENU_ITEMS):
            color = C.RED if i == len(MENU_ITEMS) - 1 else C.WHITE
            print(f"  {C.BOLD}{C.CYAN}{i+1}{C.RESET}. {color}{label}{C.RESET}")

        print()
        choice = input(f"{C.CYAN}Выбери пункт{C.RESET} [1-{len(MENU_ITEMS)}]: ").strip()
        if not choice.isdigit():
            continue
        idx = int(choice) - 1
        if not (0 <= idx < len(MENU_ITEMS)):
            continue
        label, func = MENU_ITEMS[idx]
        if func is None:
            clear()
            print(f"\n{C.GREEN}  Пока!{C.RESET}\n")
            break
        func()


if __name__ == "__main__":
    main()
