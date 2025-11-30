import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import talib as ta


class MACDModel:
    def __init__(
        self, df, interval: str, factor_col: str, annualizer: int, leverage: float
    ):
        """
        df: dfframe with time series df
        factor_col: column name for the factor to be analyzed
        interval: time interval for the df (e.g., '1d', '1h')
        annualizer: 1h = 365 *24, 1d = 365
        leverage: leverage to be used in backtest
        """

        self.df = df.copy()
        self.factor = factor_col
        self.interval = interval
        self.annualizer = annualizer
        self.leverage = leverage
        self.results = None

    def calculate_macd(self):
        """
        Calculate both the fast and slow moving average
        """

        self.df["macd"], self.df["macd_signal"], self.df["macd_hist"] = ta.MACD(
            self.df[self.factor], fastperiod=12, slowperiod=26, signalperiod=9
        )

    def generate_position(self, backtest_mode: str, lookback: int = 10):
        """
        Entry-exit logic based on MACD crossover modes.
        Ensures signal line stays above/below zero for N bars before entry.
        """

        # Pre-calculate rolling checks
        signal_above_zero = self.df["macd_signal"].rolling(lookback).min() > 0
        signal_below_zero = self.df["macd_signal"].rolling(lookback).max() < 0

        if backtest_mode == "crossover_long_only":
            self.df["position"] = np.where(
                (self.df["macd"] > self.df["macd_signal"]) &
                (self.df["macd"] > 0) &
                (self.df["macd_signal"] > 0) &
                (signal_above_zero),
                1,
                0
            )

        elif backtest_mode == "crossover_short_only":
            self.df["position"] = np.where(
                (self.df["macd"] < self.df["macd_signal"]) &
                (self.df["macd"] < 0) &
                (self.df["macd_signal"] < 0) &
                (signal_below_zero),
                -1,
                0
            )

        elif backtest_mode == "crossover_long_short":
            self.df["position"] = np.select(
                [
                    (self.df["macd"] > self.df["macd_signal"]) &
                    (self.df["macd"] > 0) &
                    (self.df["macd_signal"] > 0) &
                    (signal_above_zero),
                    
                    (self.df["macd"] < self.df["macd_signal"]) &
                    (self.df["macd"] < 0) &
                    (self.df["macd_signal"] < 0) &
                    (signal_below_zero)
                ],
                [1, -1],
                default=0
            )

        else:
            raise ValueError(f"Unknown backtest mode: {backtest_mode}")

    def calculate_3p(self):
        """
        Calculate:
        1. Trade Number
        2. Price Change
        3. PnL
        4. Cumulative PnL
        5. Performance Metrics
        """

        self.df["trades_num"] = self.df["position"].diff().abs()
        self.df["price_change"] = self.df["close"].pct_change()
        self.df["pnl"] = (
            self.df["position"].shift(1) * self.df["price_change"] * self.leverage
        ) - self.df["trades_num"] * 0.0006
        self.df["cumulative_pnl"] = self.df["pnl"].cumsum()
        self.calculate_performance()

    def calculate_performance(self):
        """Calculate:
        1. Annual Return
        2. Sharpe Ratio
        3. Max Drawdown
        4. Calmar Ratio
        5. Total Trades
        6. Trade Per Interval
        """

        # Annual return
        annual_return = self.df["pnl"].mean() * self.annualizer

        # Sharpe ratio
        sharpe_ratio = (self.df["pnl"].mean() / self.df["pnl"].std()) * np.sqrt(
            self.annualizer
        )

        # MDD
        cumulative = self.df["cumulative_pnl"]
        peak = cumulative.expanding(min_periods=1).max()
        drawdown = cumulative - peak
        max_drawdown = drawdown.min()

        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown)

        self.performance = {
            "Annual Return": annual_return,
            "Sharpe Ratio": sharpe_ratio,
            "Max Drawdown": max_drawdown,
            "Calmar Ratio": calmar_ratio,
            "Total Trades": self.df["trades_num"].sum(),
            "Trade Per Interval": self.df["trades_num"].sum() / len(self.df),
        }

    # def optimize_parameters(self, backtest_mode: str, fast_range, slow_range):
    #     """
    #     Run different combinations of fast_window and slow_window to get the best parameters.
    #     """

    #     results = []

    #     for fast_window in tqdm(fast_range, desc="Optimizing Fast MA and Slow MA"):
    #         for slow_window in slow_range:
    #             if fast_window >= slow_window:
    #                 continue  # Skip invalid combinations

    #             self.calculate_double_ma(
    #                 fast_window=fast_window, slow_window=slow_window
    #             )
    #             self.generate_position(backtest_mode)
    #             self.calculate_3p()

    #             res = {
    #                 "Factor Name": self.factor,
    #                 "Backtest Mode": backtest_mode,
    #                 "Start Time": self.df.index[0],
    #                 "End Time": self.df.index[-1],
    #                 "Fee": 0.0006,
    #                 "Interval": self.interval,
    #                 "Model": "double_ma_crossover",
    #                 "Fast Window": fast_window,
    #                 "Slow Window": slow_window,
    #                 "Leverage": self.leverage,
    #                 **self.performance,
    #             }
    #             results.append(res)

    #     self.results = pd.DataFrame(results)

    #     return results

    # def plot_heatmap(self, metric="Sharpe Ratio"):
    #     """Plot Sharpe Ratio heatmap"""

    #     if self.results is None:
    #         raise ValueError("Please run optimize_parameters()")

    #     pivot_table = self.results.pivot(
    #         index="Fast Window", columns="Slow Window", values=metric
    #     )
    #     plt.figure(figsize=(16, 12))
    #     sns.heatmap(
    #         pivot_table,
    #         annot=True,
    #         fmt=".2f",
    #         cmap="RdYlGn",
    #         cbar_kws={"label": metric},
    #     )
    #     plt.title(f"{metric} Heatmap | Fast Window vs Slow Window")
    #     plt.xticks(
    #         ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns]
    #     )
    #     plt.show()

    def plot_equity_curve(self, benchmark=None):
        """Plot equity curve over time"""

        plt.figure(figsize=(10, 6))
        self.df["cumulative_pnl"].plot(label="Total Return")

        if benchmark is not None:
            benchmark_returns = benchmark.pct_change()
            (1 + benchmark_returns).cumprod().plot(label="Benchmark")

        plt.title(
            f"Equity Curve | Interval: {self.interval} Annualizer: {self.annualizer}"
        )
        plt.ylabel("Cumulative Returns")
        plt.legend()
        plt.show()

    def plot_macd_distribution(self):
        """
        Plot MACD, Signal Line, and Histogram distribution over time.
        """

        # Ensure MACD is calculated
        if not all(col in self.df.columns for col in ["macd", "macd_signal", "macd_hist"]):
            self.calculate_macd()

        plt.figure(figsize=(12, 6))

        # --- Plot MACD and Signal Line ---
        plt.plot(self.df.index, self.df["macd"], label="MACD Line", color="blue", linewidth=1.2)
        plt.plot(self.df.index, self.df["macd_signal"], label="Signal Line", color="orange", linewidth=1.2)

        # --- Plot MACD Histogram as Bars ---
        plt.bar(
            self.df.index,
            self.df["macd_hist"],
            label="MACD Histogram",
            color=np.where(self.df["macd_hist"] >= 0, "green", "red"),
            alpha=0.4,
            width=1.0,
        )

        # --- Styling ---
        plt.title(f"MACD Distribution of {self.factor}", fontsize=14)
        plt.xlabel("Time", fontsize=12)
        plt.ylabel("MACD Value", fontsize=12)
        plt.axhline(0, color="black", linewidth=0.8, linestyle="--")  # zero line
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
