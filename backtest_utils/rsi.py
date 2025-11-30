import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import talib as ta


class RSIModel:
    def __init__(
        self, df, interval: str, factor_col: str, annualizer: int, leverage: float
    ):
        """
        df: DataFrame with time series data
        factor_col: column name for the price to analyze (e.g., 'close')
        interval: data frequency (e.g., '1d', '1h')
        annualizer: 1h = 365*24, 1d = 365
        leverage: leverage to be used in backtest
        """

        self.df = df.copy()
        self.factor = factor_col
        self.interval = interval
        self.annualizer = annualizer
        self.leverage = leverage
        self.results = None

    def calculate_rsi(self, timeperiod: int = 14):
        """
        Calculate RSI using TA-Lib
        """
        self.df["rsi"] = ta.RSI(self.df[self.factor], timeperiod=timeperiod)

    def generate_position(
        self,
        backtest_mode: str,
        overbought: float = 70,
        oversold: float = 30,
    ):
        """
        Entry-exit logic based on RSI thresholds.
        backtest_mode:
          - 'rsi_long_only' : Buy when oversold, sell when neutral
          - 'rsi_short_only': Short when overbought, close when neutral
          - 'rsi_long_short': Both directions
        """

        # Ensure RSI is available
        if "rsi" not in self.df.columns:
            self.calculate_rsi()

        long_condition = self.df["rsi"] < oversold
        exit_long_condition = self.df["rsi"] > 50

        short_condition = self.df["rsi"] > overbought
        exit_short_condition = self.df["rsi"] < 50

        if backtest_mode == "rsi_long_only":
            self.df["position"] = np.where(long_condition, 1, 0)
            self.df["position"] = np.where(exit_long_condition, 0, self.df["position"])

        elif backtest_mode == "rsi_short_only":
            self.df["position"] = np.where(short_condition, -1, 0)
            self.df["position"] = np.where(exit_short_condition, 0, self.df["position"])

        elif backtest_mode == "rsi_long_short":
            self.df["position"] = np.select(
                [long_condition, short_condition],
                [1, -1],
                default=0,
            )

        else:
            raise ValueError(f"Unknown backtest mode: {backtest_mode}")

    def calculate_3p(self):
        """
        Calculate trade count, PnL, cumulative PnL, and performance metrics.
        """
        self.df["trades_num"] = self.df["position"].diff().abs()
        self.df["price_change"] = self.df["close"].pct_change()
        self.df["pnl"] = (
            self.df["position"].shift(1) * self.df["price_change"] * self.leverage
        ) - self.df["trades_num"] * 0.0006
        self.df["cumulative_pnl"] = self.df["pnl"].cumsum()
        self.calculate_performance()

    def calculate_performance(self):
        """
        Compute performance metrics
        """
        annual_return = self.df["pnl"].mean() * self.annualizer
        sharpe_ratio = (self.df["pnl"].mean() / self.df["pnl"].std()) * np.sqrt(
            self.annualizer
        )

        cumulative = self.df["cumulative_pnl"]
        peak = cumulative.expanding(min_periods=1).max()
        drawdown = cumulative - peak
        max_drawdown = drawdown.min()

        calmar_ratio = (
            annual_return / abs(max_drawdown) if max_drawdown != 0 else np.nan
        )

        self.performance = {
            "Annual Return": annual_return,
            "Sharpe Ratio": sharpe_ratio,
            "Max Drawdown": max_drawdown,
            "Calmar Ratio": calmar_ratio,
            "Total Trades": self.df["trades_num"].sum(),
            "Trade Per Interval": self.df["trades_num"].sum() / len(self.df),
        }

    def plot_equity_curve(self, benchmark=None):
        """
        Plot cumulative PnL and optional benchmark
        """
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

    def plot_rsi_distribution(self, overbought=70, oversold=30):
        """
        Plot RSI value over time with overbought/oversold levels
        """
        if "rsi" not in self.df.columns:
            self.calculate_rsi()

        plt.figure(figsize=(12, 6))
        plt.plot(self.df.index, self.df["rsi"], label="RSI", color="blue", linewidth=1.2)
        plt.axhline(overbought, color="red", linestyle="--", label="Overbought (70)")
        plt.axhline(oversold, color="green", linestyle="--", label="Oversold (30)")
        plt.axhline(50, color="gray", linestyle="--", alpha=0.5)
        plt.title(f"RSI Distribution of {self.factor}", fontsize=14)
        plt.xlabel("Time")
        plt.ylabel("RSI Value")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
