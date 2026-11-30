"""
backtest.py — Walk-forward backtesting for the ensemble predictor.

Strategy:
  • Walk-forward: train on past N years, test on next M months, roll forward
  • Simulates realistic conditions — no future leakage
  • Tracks P&L, Sharpe, max drawdown, win rate per signal class

Usage:
  python backtest.py --ticker AAPL --strategy threshold
  python backtest.py --ticker AAPL --strategy top2     # bet only on +15%/+20%
  python backtest.py --ticker AAPL --plot
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from config import CFG, NUM_CLASSES, TARGET_CLASSES, MODELS_DIR, DATA_DIR
from data.pipeline import (
    download_ohlcv, download_market_context,
    compute_features, make_labels, build_windows,
    temporal_split, scale_splits, compute_class_weights,
)
from models.technical_lstm import (
    build_technical_lstm, train_technical_model,
    predict_proba_technical,
)
from models.meta_model import (
    MetaModel, assemble_meta_features, DecisionEngine,
)


# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    # Walk-forward windows
    train_years: int  = 3        # years of data to train each fold
    test_months: int  = 6        # months to test before retraining
    min_train_years: int = 2     # minimum before first test window

    # Capital & costs
    initial_capital: float = 100_000.0
    position_size: float   = 0.95   # fraction of capital per trade
    commission_pct: float  = 0.001  # 0.1% per trade (realistic for retail)
    slippage_pct: float    = 0.001  # 0.1% slippage

    # Signal thresholds
    buy_min_proba: float   = 0.40   # P(+10%+) to enter long
    bear_max_proba: float  = 0.45   # P(flat) above this → skip buy
    exit_class_threshold: int = 1   # exit if predicted class drops below this

    # Risk management
    stop_loss_pct: float   = 0.08   # 8% stop loss
    take_profit_pct: float = 0.20   # 20% take profit
    max_hold_days: int     = 30     # force exit after N days

    # Benchmark
    benchmark_ticker: str  = "SPY"

    save_dir: Path = field(default_factory=lambda: Path("backtest_results"))


# ─── Trade record ─────────────────────────────────────────────────────────────

@dataclass
class Trade:
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    signal_class: int = 0          # predicted class at entry
    signal_proba: float = 0.0     # P(upside) at entry
    reason: str = ""              # "take_profit" | "stop_loss" | "signal" | "timeout"
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    shares: int = 0


# ─── Core backtester ─────────────────────────────────────────────────────────

class WalkForwardBacktester:
    """
    Walk-forward backtester.

    For each fold:
      1. Train technical LSTM + meta-model on `train_years` of data
      2. Run inference on next `test_months` of data, day by day
      3. Execute trades based on DecisionEngine signals
      4. Track portfolio value, record trades
      5. Roll forward by `test_months`, repeat

    No news model in backtest (requires historical news archive — expensive).
    Uses Technical LSTM + XGBoost meta on tech features only.
    """

    def __init__(self, ticker: str, cfg: BacktestConfig = None):
        self.ticker = ticker.upper()
        self.cfg    = cfg or BacktestConfig()
        self.cfg.save_dir.mkdir(exist_ok=True)

        self.trades: List[Trade] = []
        self.equity_curve: pd.Series = None
        self.benchmark_curve: pd.Series = None

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_full_data(self, start: str = "2010-01-01") -> Tuple[pd.DataFrame, pd.DataFrame]:
        print(f"[BT] Loading data for {self.ticker}...")
        df  = download_ohlcv(self.ticker, start=start)
        ctx = download_market_context(start=start)
        return df, ctx

    def _build_fold_data(
        self,
        df: pd.DataFrame,
        ctx: pd.DataFrame,
        train_start_idx: int,
        train_end_idx: int,
    ) -> Dict:
        """Build train dataset for one fold."""
        df_fold  = df.iloc[train_start_idx:train_end_idx]
        ctx_fold = ctx.reindex(df_fold.index, method="ffill")

        features = compute_features(df_fold, ctx_fold, CFG.technical)
        labels   = make_labels(df_fold["close"], CFG.technical.forward_days)

        combined = features.join(labels.rename("label")).dropna()
        feat     = combined.drop(columns=["label"])
        lbl      = combined["label"].astype(int)

        X, y = build_windows(feat, lbl, CFG.technical.lookback_days)
        if len(X) < 100:
            return None

        splits = temporal_split(X, y, train_ratio=0.85, val_ratio=0.15)
        splits_scaled, scaler = scale_splits(splits)
        cw = compute_class_weights(splits_scaled["y_train"])

        return {
            "splits": splits_scaled,
            "scaler": scaler,
            "class_weights": cw,
            "n_features": X.shape[2],
            "feature_names": list(feat.columns),
        }

    # ── Model training for one fold ───────────────────────────────────────────

    def _train_fold_model(self, fold_data: Dict, fold_idx: int) -> object:
        """Train a quick technical LSTM for this fold."""
        # Use reduced epochs for backtest speed
        import copy
        fold_cfg = copy.deepcopy(CFG.technical)
        fold_cfg.epochs = 40
        fold_cfg.early_stop_patience = 10
        fold_cfg.lstm_units = [64, 32]    # smaller for speed

        sp = fold_data["splits"]
        model = build_technical_lstm(
            fold_data["n_features"],
            CFG.technical.lookback_days,
            fold_cfg,
        )

        from tensorflow.keras import callbacks as cb
        model.fit(
            sp["X_train"], sp["y_train"],
            validation_data=(sp["X_val"], sp["y_val"]),
            epochs=fold_cfg.epochs,
            batch_size=64,
            class_weight=fold_data["class_weights"],
            callbacks=[
                cb.EarlyStopping(patience=10, restore_best_weights=True),
                cb.ReduceLROnPlateau(patience=5, factor=0.5),
            ],
            verbose=0,
        )
        return model

    # ── Single-day inference ──────────────────────────────────────────────────

    def _predict_day(
        self,
        model,
        scaler,
        df: pd.DataFrame,
        ctx: pd.DataFrame,
        date_idx: int,
        n_features: int,
    ) -> Optional[np.ndarray]:
        """
        Predict probabilities for one day using a rolling window.
        Returns (NUM_CLASSES,) proba vector or None if not enough history.
        """
        lookback = CFG.technical.lookback_days
        start_idx = date_idx - lookback
        if start_idx < 0:
            return None

        df_window  = df.iloc[start_idx:date_idx]
        ctx_window = ctx.reindex(df_window.index, method="ffill")

        features = compute_features(df_window, ctx_window, CFG.technical)
        features = features.dropna()

        if len(features) < lookback:
            return None

        window = features.values[-lookback:].astype("float32")
        # Fill any NaNs
        col_means = np.nanmean(window, axis=0)
        inds = np.where(np.isnan(window))
        window[inds] = np.take(col_means, inds[1])

        window_scaled = scaler.transform(window.reshape(-1, n_features)).reshape(1, lookback, n_features)
        proba = model.predict(window_scaled, verbose=0)[0]

        # Pass through meta (no news → uniform prior)
        news_prior = np.full((1, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype="float32")
        X_meta = assemble_meta_features(proba.reshape(1, -1), news_prior)

        # Simple logistic combination (no meta-model trained in backtest for speed)
        # Weight: tech 80%, uniform 20%
        final = 0.8 * proba + 0.2 * (1.0 / NUM_CLASSES)
        return final

    # ── Trade execution ───────────────────────────────────────────────────────

    def _should_enter(self, proba: np.ndarray) -> bool:
        p_upside = proba[2:].sum()   # P(+10%+)
        p_flat   = proba[0]
        return p_upside >= self.cfg.buy_min_proba and p_flat < self.cfg.bear_max_proba

    def _check_exit(
        self,
        trade: Trade,
        current_price: float,
        current_proba: Optional[np.ndarray],
        days_held: int,
    ) -> Optional[str]:
        pnl = (current_price - trade.entry_price) / trade.entry_price

        if pnl <= -self.cfg.stop_loss_pct:
            return "stop_loss"
        if pnl >= self.cfg.take_profit_pct:
            return "take_profit"
        if days_held >= self.cfg.max_hold_days:
            return "timeout"
        if current_proba is not None:
            best_class = int(current_proba.argmax())
            if best_class <= self.cfg.exit_class_threshold and proba[0] > 0.5:
                return "signal_reversal"
        return None

    # ── Walk-forward loop ─────────────────────────────────────────────────────

    def run(self, start: str = "2012-01-01") -> "WalkForwardBacktester":
        df, ctx = self._load_full_data(start)
        dates   = df.index

        train_days = self.cfg.train_years * 252
        test_days  = int(self.cfg.test_months * 21)  # ~21 trading days/month

        # Benchmark: buy-and-hold SPY
        spy_df = download_ohlcv("SPY", start=start)
        spy_prices = spy_df["close"].reindex(dates, method="ffill")

        # Portfolio state
        capital     = self.cfg.initial_capital
        active_trade: Optional[Trade] = None
        equity_hist  = []
        date_hist    = []

        fold = 0
        model, scaler, n_feats = None, None, None

        print(f"\n[BT] Starting walk-forward backtest for {self.ticker}")
        print(f"     Train window: {self.cfg.train_years}y | Test window: {self.cfg.test_months}mo")
        print(f"     Capital: ${self.cfg.initial_capital:,.0f}\n")

        i = train_days  # start after first training window
        while i < len(dates):

            # ── Retrain every test_days ─────────────────────────────────
            if fold == 0 or (i - train_days) % test_days == 0:
                train_end = i
                train_start = max(0, train_end - train_days)

                print(f"  [Fold {fold+1}] Training on "
                      f"{dates[train_start].date()} → {dates[train_end-1].date()}")

                fold_data = self._build_fold_data(df, ctx, train_start, train_end)
                if fold_data is None:
                    i += test_days
                    fold += 1
                    continue

                model   = self._train_fold_model(fold_data, fold)
                scaler  = fold_data["scaler"]
                n_feats = fold_data["n_features"]
                print(f"           Model trained. Testing from {dates[i].date()}...")
                fold += 1

            # ── Daily simulation ─────────────────────────────────────
            date         = dates[i]
            close        = float(df["close"].iloc[i])
            proba        = self._predict_day(model, scaler, df, ctx, i, n_feats)

            # Check exit on open trade
            if active_trade is not None:
                days_held = (date - active_trade.entry_date).days
                reason    = self._check_exit(active_trade, close, proba, days_held)
                if reason is not None:
                    # Apply slippage on exit
                    exit_price = close * (1 - self.cfg.slippage_pct)
                    pnl_pct    = (exit_price - active_trade.entry_price) / active_trade.entry_price
                    pnl_usd    = pnl_pct * active_trade.shares * active_trade.entry_price
                    commission = exit_price * active_trade.shares * self.cfg.commission_pct

                    active_trade.exit_date  = date
                    active_trade.exit_price = exit_price
                    active_trade.pnl_pct    = round(pnl_pct * 100, 2)
                    active_trade.pnl_usd    = round(pnl_usd - commission, 2)
                    active_trade.reason     = reason

                    capital += active_trade.shares * exit_price - commission
                    self.trades.append(active_trade)
                    active_trade = None

            # Consider entry if no open trade
            if active_trade is None and proba is not None and self._should_enter(proba):
                entry_price = close * (1 + self.cfg.slippage_pct)
                commission  = entry_price * self.cfg.commission_pct
                invest      = capital * self.cfg.position_size
                shares      = int(invest / entry_price)
                if shares > 0:
                    cost = shares * entry_price + shares * entry_price * self.cfg.commission_pct
                    if cost <= capital:
                        capital -= cost
                        active_trade = Trade(
                            entry_date=date,
                            entry_price=entry_price,
                            signal_class=int(proba.argmax()),
                            signal_proba=float(proba[2:].sum()),
                            shares=shares,
                        )

            # Portfolio value = cash + open position
            position_value = active_trade.shares * close if active_trade else 0
            equity_hist.append(capital + position_value)
            date_hist.append(date)

            i += 1

        # Close any open position at end
        if active_trade is not None:
            close = float(df["close"].iloc[-1])
            active_trade.exit_date  = dates[-1]
            active_trade.exit_price = close
            active_trade.pnl_pct    = round((close - active_trade.entry_price) / active_trade.entry_price * 100, 2)
            active_trade.pnl_usd    = round(active_trade.pnl_pct / 100 * active_trade.shares * active_trade.entry_price, 2)
            active_trade.reason     = "end_of_backtest"
            self.trades.append(active_trade)

        self.equity_curve = pd.Series(equity_hist, index=date_hist)

        # Benchmark: normalised to same start capital
        bench_prices = spy_prices.reindex(date_hist).ffill()
        self.benchmark_curve = bench_prices / bench_prices.iloc[0] * self.cfg.initial_capital

        return self

    # ── Metrics ───────────────────────────────────────────────────────────────

    def compute_metrics(self) -> Dict:
        eq  = self.equity_curve
        bm  = self.benchmark_curve

        total_return = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
        bench_return = (bm.iloc[-1] / bm.iloc[0] - 1) * 100

        # Daily returns
        daily_ret = eq.pct_change().dropna()
        bench_ret = bm.pct_change().dropna()

        sharpe  = daily_ret.mean() / (daily_ret.std() + 1e-9) * np.sqrt(252)
        bench_sharpe = bench_ret.mean() / (bench_ret.std() + 1e-9) * np.sqrt(252)

        # Max drawdown
        roll_max = eq.cummax()
        drawdown = (eq - roll_max) / roll_max
        max_dd   = drawdown.min() * 100

        # Trade stats
        trades_df = pd.DataFrame([
            {
                "entry": t.entry_date, "exit": t.exit_date,
                "pnl_pct": t.pnl_pct, "pnl_usd": t.pnl_usd,
                "reason": t.reason, "class": t.signal_class,
                "conf": t.signal_proba,
            }
            for t in self.trades
        ])

        win_rate = (trades_df["pnl_pct"] > 0).mean() * 100 if len(trades_df) > 0 else 0
        avg_win  = trades_df.loc[trades_df["pnl_pct"] > 0, "pnl_pct"].mean() if len(trades_df) > 0 else 0
        avg_loss = trades_df.loc[trades_df["pnl_pct"] <= 0, "pnl_pct"].mean() if len(trades_df) > 0 else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

        return {
            "total_return_pct":   round(total_return, 2),
            "benchmark_return_pct": round(bench_return, 2),
            "alpha_pct":          round(total_return - bench_return, 2),
            "sharpe_ratio":       round(sharpe, 3),
            "bench_sharpe":       round(bench_sharpe, 3),
            "max_drawdown_pct":   round(max_dd, 2),
            "total_trades":       len(self.trades),
            "win_rate_pct":       round(win_rate, 2),
            "avg_win_pct":        round(avg_win, 2),
            "avg_loss_pct":       round(avg_loss, 2),
            "profit_factor":      round(profit_factor, 3),
            "final_capital":      round(eq.iloc[-1], 2),
            "exit_reasons":       trades_df["reason"].value_counts().to_dict() if len(trades_df) > 0 else {},
        }

    def print_metrics(self):
        m = self.compute_metrics()
        print(f"\n{'='*55}")
        print(f"  BACKTEST RESULTS — {self.ticker}")
        print(f"{'='*55}")
        print(f"  Return:        {m['total_return_pct']:>8.2f}%   (benchmark: {m['benchmark_return_pct']:.2f}%)")
        print(f"  Alpha:         {m['alpha_pct']:>8.2f}%")
        print(f"  Sharpe:        {m['sharpe_ratio']:>8.3f}    (benchmark: {m['bench_sharpe']:.3f})")
        print(f"  Max drawdown:  {m['max_drawdown_pct']:>8.2f}%")
        print(f"  Trades:        {m['total_trades']:>8d}")
        print(f"  Win rate:      {m['win_rate_pct']:>8.2f}%")
        print(f"  Avg win:       {m['avg_win_pct']:>8.2f}%")
        print(f"  Avg loss:      {m['avg_loss_pct']:>8.2f}%")
        print(f"  Profit factor: {m['profit_factor']:>8.3f}")
        print(f"  Final capital: ${m['final_capital']:>10,.2f}")
        if m['exit_reasons']:
            print(f"  Exit reasons:  {m['exit_reasons']}")
        print(f"{'='*55}\n")
        return m

    # ── Plotting ──────────────────────────────────────────────────────────────

    def plot(self, save_path: Optional[Path] = None) -> Path:
        fig = plt.figure(figsize=(14, 10))
        fig.patch.set_facecolor("#0d1117")
        gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

        color_eq  = "#00d4aa"
        color_bm  = "#6b7280"
        color_win = "#22c55e"
        color_loss= "#ef4444"

        # ── 1. Equity curve ────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, :])
        ax1.set_facecolor("#161b22")
        ax1.plot(self.equity_curve, color=color_eq, lw=1.5, label=f"{self.ticker} strategy")
        ax1.plot(self.benchmark_curve, color=color_bm, lw=1, linestyle="--", label="SPY buy & hold")
        ax1.fill_between(self.equity_curve.index, self.equity_curve, self.benchmark_curve,
                         where=self.equity_curve >= self.benchmark_curve,
                         alpha=0.15, color=color_win, label="Outperforming")
        ax1.fill_between(self.equity_curve.index, self.equity_curve, self.benchmark_curve,
                         where=self.equity_curve < self.benchmark_curve,
                         alpha=0.15, color=color_loss)
        ax1.set_title(f"{self.ticker} — Portfolio vs Benchmark", color="white", fontsize=12)
        ax1.tick_params(colors="gray")
        ax1.spines[["top","right"]].set_visible(False)
        for sp in ax1.spines.values(): sp.set_color("#30363d")
        ax1.legend(facecolor="#161b22", labelcolor="white", fontsize=9)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

        # ── 2. Drawdown ────────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[1, :])
        ax2.set_facecolor("#161b22")
        roll_max = self.equity_curve.cummax()
        dd = (self.equity_curve - roll_max) / roll_max * 100
        ax2.fill_between(dd.index, dd, 0, color=color_loss, alpha=0.6)
        ax2.plot(dd, color=color_loss, lw=0.8)
        ax2.set_title("Drawdown %", color="white", fontsize=11)
        ax2.tick_params(colors="gray")
        ax2.spines[["top","right"]].set_visible(False)
        for sp in ax2.spines.values(): sp.set_color("#30363d")
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))

        # ── 3. Trade P&L distribution ──────────────────────────────────
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.set_facecolor("#161b22")
        if self.trades:
            pnls = [t.pnl_pct for t in self.trades]
            colors = [color_win if p > 0 else color_loss for p in pnls]
            ax3.bar(range(len(pnls)), pnls, color=colors, alpha=0.8, width=0.8)
            ax3.axhline(0, color="white", lw=0.5)
        ax3.set_title("Trade P&L %", color="white", fontsize=11)
        ax3.tick_params(colors="gray")
        ax3.spines[["top","right"]].set_visible(False)
        for sp in ax3.spines.values(): sp.set_color("#30363d")

        # ── 4. Monthly returns heatmap ─────────────────────────────────
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.set_facecolor("#161b22")
        monthly = self.equity_curve.resample("ME").last().pct_change().dropna() * 100
        years   = monthly.index.year.unique()
        months  = range(1, 13)
        heatmap = np.full((len(years), 12), np.nan)
        for r, yr in enumerate(years):
            for m in months:
                mask = (monthly.index.year == yr) & (monthly.index.month == m)
                if mask.any():
                    heatmap[r, m-1] = monthly[mask].values[0]

        im = ax4.imshow(heatmap, aspect="auto", cmap="RdYlGn", vmin=-15, vmax=15)
        ax4.set_xticks(range(12))
        ax4.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"],
                            color="gray", fontsize=8)
        ax4.set_yticks(range(len(years)))
        ax4.set_yticklabels(years, color="gray", fontsize=8)
        ax4.set_title("Monthly returns %", color="white", fontsize=11)
        plt.colorbar(im, ax=ax4, fraction=0.04)
        for sp in ax4.spines.values(): sp.set_color("#30363d")

        fig.suptitle(
            f"{self.ticker} Walk-Forward Backtest",
            color="white", fontsize=14, y=0.98,
        )

        if save_path is None:
            save_path = self.cfg.save_dir / f"{self.ticker}_backtest.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"[BT] Chart saved → {save_path}")
        return save_path

    def save_results(self, ticker: str = None):
        """Save metrics and trade log to JSON/CSV."""
        t = ticker or self.ticker
        m = self.compute_metrics()
        json_path = self.cfg.save_dir / f"{t}_metrics.json"
        csv_path  = self.cfg.save_dir / f"{t}_trades.csv"

        with open(json_path, "w") as f:
            json.dump(m, f, indent=2)

        trades_df = pd.DataFrame([{
            "entry_date": t.entry_date, "exit_date": t.exit_date,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "shares": t.shares, "pnl_pct": t.pnl_pct, "pnl_usd": t.pnl_usd,
            "reason": t.reason, "signal_class": t.signal_class,
            "confidence": t.signal_proba,
        } for t in self.trades])
        if len(trades_df) > 0:
            trades_df.to_csv(csv_path, index=False)

        print(f"[BT] Metrics → {json_path}")
        print(f"[BT] Trades  → {csv_path}")
        return json_path, csv_path


# ─── Multi-ticker comparison ─────────────────────────────────────────────────

def run_multi_ticker_backtest(
    tickers: List[str],
    start: str = "2015-01-01",
    plot: bool = True,
) -> pd.DataFrame:
    """
    Run backtest for multiple tickers and print comparison table.
    """
    all_metrics = []
    for ticker in tickers:
        print(f"\n{'─'*50}")
        print(f"  Running backtest: {ticker}")
        print(f"{'─'*50}")
        try:
            bt = WalkForwardBacktester(ticker)
            bt.run(start=start)
            m = bt.print_metrics()
            m["ticker"] = ticker
            all_metrics.append(m)
            bt.save_results()
            if plot:
                bt.plot()
        except Exception as e:
            print(f"  [Error] {ticker}: {e}")
            all_metrics.append({"ticker": ticker, "error": str(e)})

    df = pd.DataFrame(all_metrics).set_index("ticker")
    cols = ["total_return_pct", "benchmark_return_pct", "alpha_pct",
            "sharpe_ratio", "max_drawdown_pct", "win_rate_pct",
            "total_trades", "profit_factor"]
    existing_cols = [c for c in cols if c in df.columns]

    print(f"\n{'='*70}")
    print("  MULTI-TICKER COMPARISON")
    print(f"{'='*70}")
    print(df[existing_cols].to_string())
    return df


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--ticker", nargs="+", default=["AAPL"],
                        help="One or more tickers to backtest")
    parser.add_argument("--start", type=str, default="2015-01-01",
                        help="Start date for backtest data")
    parser.add_argument("--train-years", type=int, default=3)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument("--plot", action="store_true", default=True,
                        help="Generate equity curve chart")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    args = parser.parse_args()

    bt_cfg = BacktestConfig(
        train_years=args.train_years,
        test_months=args.test_months,
        initial_capital=args.capital,
    )

    if len(args.ticker) == 1:
        bt = WalkForwardBacktester(args.ticker[0], bt_cfg)
        bt.run(start=args.start)
        bt.print_metrics()
        bt.save_results()
        if args.plot:
            bt.plot()
    else:
        run_multi_ticker_backtest(args.ticker, start=args.start, plot=args.plot)
