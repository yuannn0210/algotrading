import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json


class MinMaxScaling:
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

    def calculate_minmax(self, window: int):
        """Calculate min-max sclaed values for the factor"""

        self.df["min"] = self.df[self.factor].rolling(window).min()
        self.df["max"] = self.df[self.factor].rolling(window).max()
        self.df["minmax"] = (self.df[self.factor] - self.df["min"]) / (
            self.df["max"] - self.df["min"] + 1e-8
        )

    def generate_position(self, backtest_mode: str, threshold: float):
        """Entry exit logics"""

        # Define symmetric thresholds
        lower_threshold = threshold
        upper_threshold = 1 - threshold

        if backtest_mode == "tr_long_only":  # Trend long only
            self.df["position"] = np.where(self.df["minmax"] < lower_threshold, 1, 0)

        elif backtest_mode == "tr_short_only":  # Trend short only
            self.df["position"] = np.where(self.df["minmax"] > upper_threshold, -1, 0)

        elif backtest_mode == "tr_long_short":  # Trend long short
            self.df["position"] = np.where(
                self.df["minmax"] < lower_threshold,
                1,
                np.where(self.df["minmax"] > upper_threshold, -1, 0),
            )

        elif backtest_mode == "trr_short_only":  # Trend reverse long only
            self.df["position"] = np.where(self.df["minmax"] < lower_threshold, -1, 0)

        elif backtest_mode == "trr_long_only":  # Trend reverse short only
            self.df["position"] = np.where(self.df["minmax"] > upper_threshold, 1, 0)

        elif backtest_mode == "trr_long_short":  # Trend reverse long short
            self.df["position"] = np.where(
                self.df["minmax"] < lower_threshold,
                -1,
                np.where(self.df["minmax"] > upper_threshold, 1, 0),
            )

        elif backtest_mode in ["mr", "mrr"]:  # Mean reversion, mean reversion reverse

            # Mean reversion requires path-dependent signals
            positions = []
            prev_pos = 0
            midpoint = 0.5  # Neutral level for exits

            for mm in self.df["minmax"]:
                if backtest_mode == "mr":
                    if mm > upper_threshold:
                        pos = -1
                    elif mm < lower_threshold:
                        pos = 1
                    else:
                        if (prev_pos == -1 and mm <= midpoint) or (
                            prev_pos == 1 and mm >= midpoint
                        ):
                            pos = 0
                        else:
                            pos = prev_pos

                elif backtest_mode == "mrr":
                    if mm > upper_threshold:
                        pos = 1
                    elif mm < lower_threshold:
                        pos = -1
                    else:
                        if (prev_pos == 1 and mm <= midpoint) or (
                            prev_pos == -1 and mm >= midpoint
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
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown < 0 else np.nan

        self.performance = {
            "Annual Return": annual_return,
            "Sharpe Ratio": sharpe_ratio,
            "Max Drawdown": max_drawdown,
            "Calmar Ratio": calmar_ratio,
            "Total Trades": self.df["trades_num"].sum(),
            "Trade Per Interval": self.df["trades_num"].sum() / len(self.df),
            "Multiplier": "",
        }

    def optimize_parameters(self, backtest_mode: str, window_range, threshold_range):
        """
        Run different combinations of window and threshold to get the best parameters.
        """

        results = []

        for win in tqdm(window_range, desc="Optimizing Window and Threshold"):
            self.calculate_minmax(window=win)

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
                    "Model": "minmax",
                    "Window": win,
                    "Threshold": th,
                    "Leverage": self.leverage,
                    **self.performance,
                }
                results.append(res)

        self.results = pd.DataFrame(results)

        return results  # Store DataFrame for the plotting heatmap

    def plot_heatmap(self, metric="Sharpe Ratio"):
        """
        Plot Sharpe Ratio heatmap for different window and threshold combinations.
        """

        if self.results is None:
            raise ValueError("Run optimize_parameters() first")

        pivot_table = self.results.pivot(
            index="Window", columns="Threshold", values=metric
        )

        plt.figure(figsize=(16, 12))
        sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="RdYlGn")
        plt.title(f"{metric} Heatmap | Window vs Threshold")
        plt.xticks(
            ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns]
        )
        plt.show()

    def plot_equity_curve(self, benchmark=None):
        """
        Plot equity curve over time
        """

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

    def plot_minmax_distribution(self, window: int):
        """Plot Min-Max values over time"""

        print(f"Calculating min-max values with window size: {window}")
        self.calculate_minmax(window=window)

        plt.figure(figsize=(12, 6))
        plt.plot(self.df.index, self.df["minmax"], label="MinMax", color="blue")
        plt.axhline(0.5, color="black", linestyle="--", label="Midpoint")
        plt.title("Min-Max Normalized Values")
        plt.xlabel("Time")
        plt.ylabel("Normalized Value")
        plt.legend()
        plt.show()
