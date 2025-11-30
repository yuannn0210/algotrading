import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json


class SingleEMAModel:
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

    def calculate_ema(self, window: int):
        """Calulate single ema"""

        self.df["single_ema"] = (
            self.df[self.factor].ewm(span=window, adjust=False).mean()
        )

    def generate_position(self, backtest_mode: str, multiplier: float):
        """Entry-exit logics"""

        # Calculate adjusted bands
        self.df["upper_band"] = self.df["single_ema"] * (1 + multiplier)
        self.df["lower_band"] = self.df["single_ema"] * (1 - multiplier)

        if backtest_mode == "tr_long_only":  # Trend long only
            self.df["position"] = np.where(
                self.df[self.factor] > self.df["upper_band"], 1, 0
            )

        elif backtest_mode == "tr_short_only":  # Trend short only
            self.df["position"] = np.where(
                self.df[self.factor] < self.df["lower_band"], -1, 0
            )

        elif backtest_mode == "tr_long_short":  # Trend long short
            self.df["position"] = np.where(
                self.df[self.factor] > self.df["upper_band"],
                1,
                np.where(self.df[self.factor] < self.df["lower_band"], -1, 0),
            )

        elif backtest_mode == "trr_short_only":  # Trend reverse long only
            self.df["position"] = np.where(
                self.df[self.factor] > self.df["upper_band"], -1, 0
            )

        elif backtest_mode == "trr_long_only":  # Trend reverse short only
            self.df["position"] = np.where(
                self.df[self.factor] < self.df["lower_band"], 1, 0
            )

        elif backtest_mode == "trr_long_short":  # Trend reverse long short
            self.df["position"] = np.where(
                self.df[self.factor] > self.df["upper_band"],
                -1,
                np.where(self.df[self.factor] < self.df["lower_band"], 1, 0),
            )

        elif backtest_mode in ["mr", "mrr"]:  # Mean reversion, mean reversion reverse
            positions = []
            prev_pos = 0

            for price, upper, lower in zip(
                self.df[self.factor], self.df["upper_band"], self.df["lower_band"]
            ):
                if backtest_mode == "mr":
                    if price > upper:
                        pos = -1
                    elif price < lower:
                        pos = 1
                    else:
                        if (price <= upper and prev_pos == -1) or (
                            price >= lower and prev_pos == 1
                        ):
                            pos = 0
                        else:
                            pos = prev_pos

                elif backtest_mode == "mrr":
                    if price > upper:
                        pos = 1
                    elif price < lower:
                        pos = -1
                    else:
                        if (price <= upper and prev_pos == 1) or (
                            price >= lower and prev_pos == -1
                        ):
                            pos = 0
                        else:
                            pos = prev_pos

                positions.append(pos)
                prev_pos = pos

            self.df["position"] = positions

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

    def optimize_parameters(
        self,
        backtest_mode,
        window_range,
        multiplier_range
    ):
        """
        Run different combinations of window and multiplier to get the best parameters.
        """

        results = []

        for window in tqdm(window_range, desc="Optimizing Window and Multiplier"):
            self.calculate_ema(window=window)

            for multiplier in multiplier_range:
                self.generate_position(
                    backtest_mode=backtest_mode, multiplier=multiplier
                )
                self.calculate_3p()

                res = {
                    "Factor Name": self.factor,
                    "Backtest Mode": backtest_mode,
                    "Start Time": self.df.index[0],
                    "End Time": self.df.index[-1],
                    "Fee": 0.0006,
                    "Interval": self.interval,
                    "Model": "single_ema_band",
                    "Window": window,
                    "Multiplier": multiplier,
                    "Leverage": self.leverage,
                    **self.performance,
                }
                results.append(res)

        self.results = pd.DataFrame(results)
        
        return results

    def plot_heatmap(self, metric="Sharpe Ratio"):
        """Plot Sharpe Ratio heatmap"""

        if self.results is None:
            raise ValueError("Please optimize_parameters()")
        pivot_table = self.results.pivot(
            index="Window", columns="Multiplier", values=metric
        )
        plt.figure(figsize=(16, 12))
        sns.heatmap(
            pivot_table,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            cbar_kws={"label": metric},
        )
        plt.title(f"{metric} Heatmap | Window vs Multiplier")
        plt.xticks(
            ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns]
        )
        plt.show()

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

    def plot_single_ema_distribution(self, window: int):
        """Plot single EMA graph"""

        print(f"Calculating Single MA with window size: {window}")
        self.df["single_ema"] = self.df[self.factor].rolling(window).mean()
        plt.figure(figsize=(12, 6))
        plt.plot(
            self.df.index,
            self.df[self.factor],
            label=f"{self.factor}",
            color="blue",
        )
        plt.plot(
            self.df.index, self.df["single_ema"], label="Single EMA", color="orange"
        )
        plt.title(f"Single MA of {self.factor}")
        plt.xlabel("Time")
        plt.ylabel("Single EMA")
        plt.legend()
        plt.show()
