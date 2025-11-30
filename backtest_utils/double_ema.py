import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json


class DoubleEMAModel:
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

    def calculate_double_ema(self, fast_window: int, slow_window: int):
        """Calculate the double ema"""

        self.df["fast_ema"] = (
            self.df[self.factor].ewm(span=fast_window, adjust=False).mean()
        )
        self.df["slow_ema"] = (
            self.df[self.factor].ewm(span=slow_window, adjust=False).mean()
        )

    def generate_position(self, backtest_mode: str):
        """Entry-exit logics"""

        if backtest_mode == "crossover_long_only":
            self.df["position"] = np.where(
                self.df["fast_ema"] > self.df["slow_ema"], 1, 0
            )

        elif backtest_mode == "crossover_short_only":
            self.df["position"] = np.where(
                self.df["fast_ema"] < self.df["slow_ema"], -1, 0
            )

        elif backtest_mode == "crossover_long_short":
            self.df["position"] = np.where(
                self.df["fast_ema"] > self.df["slow_ema"],
                1,
                np.where(self.df["fast_ema"] < self.df["slow_ema"], -1, 0),
            )

        elif backtest_mode == "crossover_reversal_long_short":
            self.df["position"] = np.where(
                self.df["fast_ema"] > self.df["slow_ema"],
                -1,
                np.where(self.df["fast_ema"] < self.df["slow_ema"], 1, 0),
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
        return self.df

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

    def optimize_parameters(
        self,
        backtest_mode: str,
        fast_range,
        slow_range,
    ):
        """
        Run different combinations of fast_window and slow_window to get the best parameters.
        """

        results = []

        for fast_window in tqdm(fast_range, desc="Optimizing Fast EMA and Slow EMA"):
            for slow_window in slow_range:
                if fast_window >= slow_window:
                    continue  # Skip invalid combinations

                self.calculate_double_ema(
                    fast_window=fast_window, slow_window=slow_window
                )
                self.generate_position(backtest_mode)
                self.calculate_3p()

                res = {
                    "Factor Name": self.factor,
                    "Backtest Mode": backtest_mode,
                    "Start Time": self.df.index[0],
                    "End Time": self.df.index[-1],
                    "Fee": 0.0006,
                    "Interval": self.interval,
                    "Model": "double_ema_crossover",
                    "Fast Window": fast_window,
                    "Slow Window": slow_window,
                    "Leverage": self.leverage,
                    **self.performance,
                }
                results.append(res)

        self.results = pd.DataFrame(results)
        
        return results

    def plot_heatmap(self, metric="Sharpe Ratio"):
        """Plot Sharpe Ratio heatmap"""

        if self.results is None:
            raise ValueError("Please run optimize_parameters()")
        pivot_table = self.results.pivot(
            index="Fast Window", columns="Slow Window", values=metric
        )
        plt.figure(figsize=(16, 12))
        sns.heatmap(
            pivot_table,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            cbar_kws={"label": metric},
        )
        plt.title(f"{metric} Heatmap | Fast Window vs Slow Window")
        plt.xticks(
            ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns]
        )
        plt.show()

    def plot_equity_curve(self, benchmark=None):
        """Plot equity curve over time"""

        plt.figure(figsize=(10, 6))
        self.df["cumulative_pnl"].plot(label="Total return")

        if benchmark is not None:
            benchmark_returns = benchmark.pct_change()
            (1 + benchmark_returns).cumprod().plot(label="Benchmark")

        plt.title(
            f"Equity Curve | Interval: {self.interval} Annualizer: {self.annualizer}"
        )
        plt.ylabel("Cumulative Returns")
        plt.legend()
        plt.show()

    def plot_double_ema_distribution(self, fast_window, slow_window):
        """Plot double exponential moving average"""

        self.calculate_double_ema(fast_window=fast_window, slow_window=slow_window)
        plt.figure(figsize=(12, 6))
        plt.plot(
            self.df.index, self.df[self.factor], label=f"{self.factor}", color="blue"
        )
        plt.plot(
            self.df.index,
            self.df["fast_ema"],
            label=f"Fast EMA ({fast_window})",
            color="orange",
        )
        plt.plot(
            self.df.index,
            self.df["slow_ema"],
            label=f"Slow EMA ({slow_window})",
            color="green",
        )
        plt.title(f"Double EMA of {self.factor}")
        plt.xlabel("Time")
        plt.ylabel("Double EMA")
        plt.legend()
        plt.show()