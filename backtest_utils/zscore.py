import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json


class ZscoreModel:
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

    def calculate_zscore(self, window: int):
        """
        Calculate Z-Score for the factor over a rolling window.
        """

        self.df["mean"] = self.df[self.factor].rolling(window).mean()
        self.df["std"] = self.df[self.factor].rolling(window).std()
        self.df["z_score"] = (self.df[self.factor] - self.df["mean"]) / self.df["std"]

    def generate_position(self, backtest_mode: str, threshold: float):
        """
        Entry exit logics
        """

        if backtest_mode == "tr_long_only":  # trend long only
            self.df["position"] = np.where(self.df["z_score"] > threshold, 1, 0)

        elif backtest_mode == "tr_short_only":  # trend short only
            self.df["position"] = np.where(self.df["z_score"] < -threshold, -1, 0)

        elif backtest_mode == "tr_long_short":  # trend long & short
            self.df["position"] = np.where(
                self.df["z_score"] > threshold,
                1,
                np.where(self.df["z_score"] < -threshold, -1, 0),
            )

        elif backtest_mode == "trr_short_only":  # trend reverse long only
            self.df["position"] = np.where(self.df["z_score"] > threshold, -1, 0)

        elif backtest_mode == "trr_long_only":  # trend reverse short only
            self.df["position"] = np.where(self.df["z_score"] < -threshold, 1, 0)

        elif backtest_mode == "trr_long_short":  # trend reverse long & short
            self.df["position"] = np.where(
                self.df["z_score"] > threshold,
                -1,
                np.where(self.df["z_score"] < -threshold, 1, 0),
            )

        elif backtest_mode in ["mr", "mrr"]:  # mean reversion, mean reversion reverse
            positions = []
            prev_pos = 0

            for z in self.df["z_score"]:
                if backtest_mode == "mr":
                    if z > threshold:
                        pos = -1
                    elif z < -threshold:
                        pos = 1
                    else:
                        if (z <= 0 and prev_pos == -1) or (z >= 0 and prev_pos == 1):
                            pos = 0
                        else:
                            pos = prev_pos

                elif backtest_mode == "mrr":
                    if z > threshold:
                        pos = 1
                    elif z < -threshold:
                        pos = -1
                    else:
                        if (z <= 0 and prev_pos == 1) or (z >= 0 and prev_pos == -1):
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
            "Total Trades": self.df["trades_num"].sum(),  # Total number of trades
            "Multiplier": "",
            "Trade Per Interval": self.df["trades_num"].sum()
            / len(self.df),  # Average trades per interval,
        }

    def optimize_parameters(self, backtest_mode: str, window_range, threshold_range):
        """
        Run different combinations of window and threshold to get the best parameters.
        """

        results = []  # This is a list of dicts

        for win in tqdm(window_range, desc="Optimizing Window and Threshold"):
            self.calculate_zscore(window=win)

            for th in threshold_range:
                self.generate_position(backtest_mode=backtest_mode, threshold=th)
                self.calculate_3p()

                res = {
                    "Factor Name": self.factor,
                    "Backtest Mode": backtest_mode,
                    "Start Time": self.df.index[0],
                    "End Time": self.df.index[-1],
                    "Fee": 0.0006,
                    "Interval": self.interval,
                    "Model": "z-score",
                    "Window": win,
                    "Threshold": th,
                    "Leverage": self.leverage,
                    **self.performance,
                }
                results.append(res)

        self.results = pd.DataFrame(results)  # Store DataFrame for the plotting heatmap

        return results  # Return the raw list of dicts

    def plot_heatmap(self, metric="Sharpe Ratio"):
        """
        Plot Sharpe Ratio heatmap for different window and threshold combinations.
        """

        if self.results is None:
            raise ValueError("Plese run the function optimize_parameters()")

        pivot_table = self.results.pivot(
            index="Window", columns="Threshold", values=metric
        )

        plt.figure(figsize=(16, 12))
        sns.heatmap(
            pivot_table,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            cbar_kws={"label": metric},
        )
        plt.title(f"{metric} Heatmap | Window vs Threshold")
        plt.xticks(
            ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns]
        )
        plt.show()

    def plot_equity_curve(self, benchmark=None):
        """Plot equity curve"""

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

    def plot_zscore_distribution(self, window: int):
        """Plot Z-Score Grpah over time."""

        print(f"Calculating Z-Score with window size: {window}")
        self.df["mean"] = self.df[self.factor].rolling(window).mean()
        self.df["std"] = self.df[self.factor].rolling(window).std()
        self.df["z_score"] = (self.df[self.factor] - self.df["mean"]) / self.df["std"]

        plt.figure(figsize=(12, 6))
        plt.plot(self.df.index, self.df["z_score"], label="Z-Score", color="blue")
        plt.axhline(0, color="black", linestyle="--")  # Optional: add zero line
        plt.title("Z-Score Over Time")
        plt.xlabel("Time")
        plt.ylabel("Z-Score")
        plt.legend()
        plt.show()
