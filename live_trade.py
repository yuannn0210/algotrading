from cybotrade.strategy import Strategy as BaseStrategy
from cybotrade.runtime import StrategyTrader
from cybotrade.models import RuntimeConfig, RuntimeMode, Exchange, OrderSide, OrderStatus, OrderParams, Position, PositionData, Symbol, TimeInForce
from cybotrade.permutation import Permutation
from datetime import datetime, timezone, timedelta
from logging.handlers import TimedRotatingFileHandler
import numpy as np
import pandas as pd
import logging
import colorlog
import asyncio
import requests
from dotenv import load_dotenv
import os
from live_utils import load_env_api, send_telegram_message

TG_BOT_CHAT_ID, TG_BOT_TOKEN, CYBOTRADE_API_KEY, CYBOTRADE_API_SECRET = load_env_api()
    
class Strategy(BaseStrategy):
    
    # Strategy Settings
    exchange = Exchange.BybitLinear
    symbol = Symbol(base="BTC", quote="USDT")
    log_file = '01_alpha.log'
    quantity = 0.001
    
    # Set Parameter
    window_length = 0
    threshold = 0
    
    def __init__(self):
        handler = colorlog.StreamHandler()
        handler.setFormatter(colorlog.ColoredFormatter(f"%(log_color)s{Strategy.LOG_FORMAT}"))
        file_handler = TimedRotatingFileHandler(filename=self.log_file, when="h")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(Strategy.LOG_FORMAT))
        super().__init__(log_level=logging.INFO, handlers=[handler, file_handler])
    
    async def on_candle_closed(self, strategy, topic, symbol):
        close_data = self.data_map[topic]
        close_array = np.array([float(c['close']) for c in close_data])
        start_time = close_data[-1]['start_time']
        
        # Convert to series
        close_series = pd.Series(close_array)

        # Median (instead of mean)
        median = close_series.rolling(window=self.window_length).median().to_numpy()

        # Median Absolute Deviation (MAD)
        mad = close_series.rolling(window=self.window_length).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True
        ).to_numpy()

        # Robust z-score
        robust_zscore = (close_series.to_numpy() - median) / (mad +  + 1e-8)
        
        # Check the current position
        current_position = await strategy.position(exchange=self.exchange, symbol=symbol)     
        
        print(f'Current Long Position Quantity: {current_position.long.quantity}\n')
        print(f'Current Long Position Average Price: {current_position.long.avg_price}\n')
        print(f"Time: {datetime.fromtimestamp(start_time / 1000.0)}")   

        print(robust_zscore[-1])
        
        # Enter long position if robust z-score exceeds threshold and no current long position
        if robust_zscore[-1] >= self.threshold and current_position.long.quantity == 0.0:
            await self.try_open_long(strategy, start_time, TG_BOT_CHAT_ID, TG_BOT_TOKEN)
        # Exit long position if robust z-score drops below threshold and there is a current long position
        elif current_position.long.quantity > 0.0 and robust_zscore[-1] < self.threshold:
            await self.try_close_long_position(strategy, current_position, TG_BOT_CHAT_ID, TG_BOT_TOKEN)
        else:
            logging.info(f"No action taken. \nCurrent Position: {current_position.long.quantity} \nRobust Z-Score: {robust_zscore[-1]}")

    # Self defined functions to open long position
    async def try_open_long(self, strategy, start_time, TG_BOT_CHAT_ID, TG_BOT_TOKEN):
        try:
            order = await strategy.open(
                exchange = self.exchange,
                side = OrderSide.Buy,
                quantity = self.quantity,
                symbol = self.symbol,
                is_hedge_mode = False,
                is_post_only = False,
                limit = None,
                time_in_force = None,
                take_profit = None,
                stop_loss = None
            )
            
            logging.info(f"\n\nLong order placed: {order}\n\n")
            
            if order:
                message = (f'Exchange: {self.exchange}\n'
                f'Symbol: {self.symbol.base}/{self.symbol.quote}\n'
                f'Action: Open Long\n'
                f'Quantity: {self.quantity}\n'
                f'Time: {datetime.fromtimestamp(start_time / 1000.0)}\n'
                )
                logging.info(message)
                send_telegram_message(message, TG_BOT_CHAT_ID, TG_BOT_TOKEN)
        except Exception as e:
            logging.error(f"\n\nError opening long position: {e}\n\n")
     
    # Self defined functions to close long position
    async def try_close_long_position(self, strategy, current_position, TG_BOT_CHAT_ID, TG_BOT_TOKEN):
        try:
            order = await strategy.close(
                exchange = self.exchange,
                side = OrderSide.Sell,
                quantity = current_position.long.quantity,
                symbol = self.symbol,
                is_hedge_mode = False,
                time_in_force = None,
            )   
            
            logging.info(f"\n\nLong order closed\n\n")
            
            if order:
                message = (f'Exchange: {self.exchange}\n'
                f'Symbol: {self.symbol.base}/{self.symbol.quote}\n'
                f'Action: Close Long\n'
                f'Quantity: {current_position.long.quantity}\n')
                logging.info(message)
                send_telegram_message(message, TG_BOT_CHAT_ID, TG_BOT_TOKEN)
        
        except Exception as e:
            logging.error(f"\n\nError closing long position: {e}\n\n")

config = RuntimeConfig(
    mode=RuntimeMode.LiveTestnet,
    candle_topics=["bybit-linear|candle?symbol=BTCUSDT&interval=1d"], # Use 1m candles for testing finally have to use the 1d
    datasource_topics=[],
    active_order_interval=5,
    initial_capital=10000.0,
    exchange_keys="credentials.json",
    data_count=100,
    api_key=CYBOTRADE_API_KEY,
    api_secret=CYBOTRADE_API_SECRET,
)

permutation = Permutation(config)
hyper_parameters = {}

async def start():
    await permutation.run(hyper_parameters, Strategy)

asyncio.run(start())
