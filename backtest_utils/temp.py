import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json

class ZscoreModel:
    def __init__(self, data, interval, factor_col, annualizer):

        """
        data: dataframe with time series data
        factor_col: column name for the factor to be analyzed
        interval: time interval for the data (e.g., '1d', '1h')
        annualizer: 1h = 365 *24, 1d = 365
        """
        
        self.data = data.copy()
        self.factor = factor_col
        self.results = None
        self.interval = interval
        self.annualizer = annualizer
    
    def calculate_zscore(self, window):
        
        """
        Calculate Z-Score for the factor over a rolling window.
        """
        
        self.data['mean'] = self.data[self.factor].rolling(window).mean()
        self.data['std'] = self.data[self.factor].rolling(window).std()
        self.data['z_score'] = (self.data[self.factor] - self.data['mean']) / self.data['std']
        return self.data
    
    def generate_position(self, backtest_mode, threshold):
        
        """
        Entry exit logics
        """

        if backtest_mode == 'tr_long_only':  # trend long only
            self.data['position'] = np.where(self.data['z_score'] > threshold, 1, 0)

        elif backtest_mode == 'tr_short_only':  # trend short only
            self.data['position'] = np.where(self.data['z_score'] < -threshold, -1, 0)

        elif backtest_mode == 'tr_long_short':  # trend long & short
            self.data['position'] = np.where(
                self.data['z_score'] > threshold, 1,
                np.where(self.data['z_score'] < -threshold, -1, 0)
            )

        elif backtest_mode == 'trr_long_only':  # trend reverse long only
            self.data['position'] = np.where(self.data['z_score'] > threshold, -1, 0)

        elif backtest_mode == 'trr_short_only':  # trend reverse short only
            self.data['position'] = np.where(self.data['z_score'] < -threshold, 1, 0)

        elif backtest_mode == 'trr_long_short':  # trend reverse long & short
            self.data['position'] = np.where(
                self.data['z_score'] > threshold, -1,
                np.where(self.data['z_score'] < -threshold, 1, 0)
            )

        elif backtest_mode in ['mr', 'mrr']: # mean reversion, mean reversion reverse
            positions = []
            prev_pos = 0

            for z in self.data['z_score']:
                if backtest_mode == 'mr':
                    if z > threshold:
                        pos = -1
                    elif z < -threshold:
                        pos = 1
                    else:
                        if (z <= 0 and prev_pos == -1) or (z >= 0 and prev_pos == 1):
                            pos = 0
                        else:
                            pos = prev_pos

                elif backtest_mode == 'mrr':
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

            self.data['position'] = positions

        else:
            raise ValueError(f"Unknown backtest mode: {backtest_mode}")

        return self.data
    
    def run_backtest(self, annualizer, leverage=1):
        
        """
        Calculate:
        1. Trade Number
        2. Price Change
        3. PnL
        4. Cumulative PnL
        5. Performance Metrics
        """
        
        self.data['trades_num']=self.data['position'].diff().abs()
        self.data['price_change'] = self.data['close'].pct_change()
        self.data['pnl'] =(self.data['position'].shift(1) * self.data['price_change'] * leverage) - self.data['trades_num'] * 0.0006
        self.data['cumulative_pnl'] = self.data['pnl'].cumsum()
        self.calculate_performance(annualizer)
        return self.data
    
    def calculate_performance(self, annualizer):
        
        """Calculate:
        1. Annual Return
        2. Sharpe Ratio
        3. Max Drawdown
        4. Calmar Ratio
        5. Total Trades
        6. Trade Per Interval
        """

        # Annual return
        annual_return = self.data['pnl'].mean() * annualizer
        
        # Sharpe ratio
        sharpe_ratio = (self.data['pnl'].mean() / self.data['pnl'].std()) * np.sqrt(annualizer)
        
        # MDD
        cumulative = self.data['cumulative_pnl']
        peak = cumulative.expanding(min_periods=1).max()
        drawdown = cumulative - peak
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown)
        
        self.performance = {
            'Annual Return': annual_return,
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown': max_drawdown,
            'Calmar Ratio': calmar_ratio,
            'Total Trades': self.data['trades_num'].sum(),  # Total number of trades
            'Multiplier':'',
            'Trade Per Interval': self.data['trades_num'].sum()/ len(self.data) # Average trades per interval,
        }

    def optimize_parameters(self, annualizer, backtest_mode, return_dict=False, window_range=range(100, 751, 50), 
                        threshold_range=np.arange(1,10.1, 1), leverage=1):
        
        """
        Run different combinations of window and threshold to get the best parameters.
        """

        results = []  # This is a list of dicts
        
        for window in tqdm(window_range, desc='Optimizing Window and Threshold'):
            self.calculate_zscore(window=window)
            
            for threshold in threshold_range:
                self.generate_position(backtest_mode=backtest_mode, threshold=threshold)
                self.run_backtest(annualizer, leverage=leverage)
                
                res = {
                    'Factor Name': self.factor,
                    'Backtest Mode': backtest_mode,
                    'Start Time': self.data.index[0],
                    'End Time': self.data.index[-1],
                    'Fee': 0.0006,
                    'Interval':self.interval ,
                    'Model': 'z-score',
                    'Window': window,
                    'Threshold': threshold,
                    'Leverage': leverage,
                    **self.performance
                }
                results.append(res)
        
        self.results = pd.DataFrame(results)  # Store DataFrame for other methods
        
        if return_dict:
            return results  # Return the raw list of dicts
        else:
            return self.results  # Default: Return DataFrame
        
    def plot_heatmap(self, metric='Sharpe Ratio'):
        
        """
        Plot Sharpe Ratio heatmap for different window and threshold combinations.
        """
        
        if self.results is None:
            raise ValueError("Plese run the function optimize_parameters()")
            
        pivot_table = self.results.pivot(index='Window', 
                                       columns='Threshold', 
                                       values=metric)
        
        plt.figure(figsize=(16, 12))
        sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap='RdYlGn',
                   cbar_kws={'label': metric})
        plt.title(f'{metric} Heatmap | Window vs Threshold')
        plt.xticks(ticks=plt.xticks()[0], labels=[f"{x:.2f}" for x in pivot_table.columns])
        plt.show()
        
    def plot_equity_curve(self, benchmark=None):
        
        """Plot equity curve"""
        
        plt.figure(figsize=(10, 6))
        self.data['cumulative_pnl'].plot(label='Total Return')
        
        if benchmark is not None:
            benchmark_returns = benchmark.pct_change()
            (1 + benchmark_returns).cumprod().plot(label='Benchmark')
        
        plt.title(f'Equity Curve | Interval: {self.interval} Annualizer: {self.annualizer}')
        plt.ylabel('Cumulative Returns')
        plt.legend()
        plt.show()
        
    def plot_zscore_distribution(self, window):
        
        """Plot Z-Score Grpah over time."""
        
        print (f"Calculating Z-Score with window size: {window}")
        self.data['mean'] = self.data[self.factor].rolling(window).mean()
        self.data['std'] = self.data[self.factor].rolling(window).std()
        self.data['z_score'] = (self.data[self.factor] - self.data['mean']) / self.data['std']
        
        plt.figure(figsize=(12,6))
        plt.plot(self.data.index, self.data['z_score'], label='Z-Score', color='blue')
        plt.axhline(0, color='black', linestyle='--')  # Optional: add zero line
        plt.title('Z-Score Over Time')
        plt.xlabel('Time')
        plt.ylabel('Z-Score')
        plt.legend()
        plt.show()

def run_single_zscore_performance(data, interval, factor_col, window, threshold, backtest_mode, annualizer, leverage):
    
        """
        Run a single Z-score backtest for given window & threshold.
        Prints the performance and returns the backtest object.
        """
        
        bt = ZscoreModel(data, interval, factor_col=factor_col, annualizer=annualizer)
        bt.calculate_zscore(window=window)
        bt.generate_position(backtest_mode=backtest_mode, threshold=threshold)
        bt.run_backtest(annualizer, leverage)

        print(f"\n=== Single Run | mode: {backtest_mode} | window: {window} | threshold: {threshold} | leverage: {leverage} ===")
        print(json.dumps(bt.performance, indent=4))

        return bt