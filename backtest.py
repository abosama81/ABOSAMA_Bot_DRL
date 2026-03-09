"""
ABOSAMA Bot DRL - Professional Backtest Script with Debug & Force Actions
Untuk menguji performance model PPO pada data XAUUSD M5
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class BacktestEngine:
    """Backtest Engine untuk ABOSAMA Bot DRL"""
    
    def __init__(self, model_path, data_path="data/XAUUSD_M5.csv", 
                 initial_balance=10000, commission=0.1):
        """
        Initialize backtest engine
        
        Args:
            model_path: Path to trained model
            data_path: Path to XAUUSD M5 data
            initial_balance: Starting balance
            commission: Commission per trade in pips
        """
        self.model_path = model_path
        self.data_path = data_path
        self.initial_balance = initial_balance
        self.commission = commission
        
        # Load model
        logger.info(f"📥 Loading model: {model_path}")
        self.model = PPO.load(model_path)
        logger.info("✅ Model loaded successfully")
        
        # Check observation space
        logger.info(f"    Model expects observation space: {self.model.observation_space}")
        
        # Load data
        self.load_data()
        
        # Backtest results
        self.results = {}
        self.consecutive_losses = 0
        self.entry_price = 0
        self.entry_idx = 0
        self.position = 0
        
    def load_data(self):
        """Load and prepare XAUUSD data"""
        logger.info(f"📥 Loading data: {self.data_path}")
        
        try:
            df = pd.read_csv(self.data_path)
            
            # Check if datetime column exists
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
            else:
                # Create synthetic datetime
                df.index = pd.date_range(start='2025-01-01', periods=len(df), freq='5min')
            
            logger.info(f"✅ Data loaded: {len(df)} bars")
            logger.info(f"    Date range: {df.index[0]} to {df.index[-1]}")
            logger.info(f"    Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
            
            self.data = df
            
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            sys.exit(1)
    
    def calculate_rsi(self, idx, period=14):
        """Calculate RSI indicator"""
        if idx < period + 1:
            return 50
        
        gains = 0
        losses = 0
        for i in range(period):
            current_idx = idx - i
            prev_idx = current_idx - 1
            if prev_idx < 0:
                continue
                
            change = self.data.iloc[current_idx]['close'] - self.data.iloc[prev_idx]['close']
            if change > 0:
                gains += change
            else:
                losses -= change
        
        avg_gain = gains / period
        avg_loss = losses / period
        
        if avg_loss == 0:
            return 100
        else:
            rs = avg_gain / avg_loss
            return 100 - (100 / (1 + rs))
    
    def calculate_macd(self, idx):
        """Calculate MACD indicator"""
        if idx < 26:
            return 0
        
        # Simple moving averages as approximation
        ema12 = self.data.iloc[idx-12:idx]['close'].mean()
        ema26 = self.data.iloc[idx-26:idx]['close'].mean()
        return ema12 - ema26
    
    def calculate_atr(self, idx, period=14):
        """Calculate ATR indicator"""
        if idx < period + 1:
            return self.data.iloc[idx]['high'] - self.data.iloc[idx]['low']
        
        true_ranges = []
        for i in range(period):
            current_idx = idx - i
            prev_idx = current_idx - 1
            if prev_idx < 0:
                continue
                
            high = self.data.iloc[current_idx]['high']
            low = self.data.iloc[current_idx]['low']
            prev_close = self.data.iloc[prev_idx]['close']
            
            tr = max(
                high - low,
                abs(high - prev_close),
                abs(low - prev_close)
            )
            true_ranges.append(tr)
        
        return sum(true_ranges) / len(true_ranges)
    
    def calculate_bollinger_position(self, idx, period=20):
        """Calculate Bollinger Band position (0-1)"""
        if idx < period:
            return 0.5
        
        sma = self.data.iloc[idx-period:idx]['close'].mean()
        std = self.data.iloc[idx-period:idx]['close'].std()
        
        bb_upper = sma + 2 * std
        bb_lower = sma - 2 * std
        
        current_close = self.data.iloc[idx]['close']
        
        if bb_upper - bb_lower == 0:
            return 0.5
        
        return (current_close - bb_lower) / (bb_upper - bb_lower)
    
    def calculate_current_pnl(self, idx):
        """Calculate current P&L for open position"""
        if self.position == 0:
            return 0
        
        current_price = self.data.iloc[idx]['close']
        
        if self.position == 1:  # Long
            return (current_price - self.entry_price) * 100
        else:  # Short
            return (self.entry_price - current_price) * 100
    
    def get_observation(self, idx, position, balance):
        """Create observation vector for model - EXACTLY 25 features"""
        
        # Get current data point
        current = self.data.iloc[idx]
        current_price = current['close']
        
        # Initialize observation list
        obs = []
        
        # ============================================
        # 1. PRICE DATA (5 features)
        # ============================================
        obs.append(current_price)                    # Current price
        obs.append(current['high'])                   # Current high
        obs.append(current['low'])                    # Current low
        obs.append(current['volume'])                  # Volume
        obs.append(current['high'] - current['low'])   # Volatility
        
        # ============================================
        # 2. TECHNICAL INDICATORS (10 features)
        # ============================================
        
        # RSI (normalized to 0-1)
        rsi = self.calculate_rsi(idx)
        obs.append(rsi / 100)  # Normalize RSI
        
        # MACD (normalized)
        macd = self.calculate_macd(idx)
        obs.append(macd / current_price if current_price != 0 else 0)
        
        # Bollinger position (0-1)
        bb_pos = self.calculate_bollinger_position(idx)
        obs.append(bb_pos)
        
        # ATR
        atr = self.calculate_atr(idx)
        obs.append(atr)
        
        # Volume ratio
        if idx > 20:
            avg_volume = self.data.iloc[idx-20:idx]['volume'].mean()
            volume_ratio = current['volume'] / avg_volume if avg_volume > 0 else 1
            obs.append(min(volume_ratio, 3))  # Cap at 3
        else:
            obs.append(1)
        
        # SMA ratios
        if idx > 50:
            sma20 = self.data.iloc[idx-20:idx]['close'].mean()
            sma50 = self.data.iloc[idx-50:idx]['close'].mean()
            obs.append(sma20 / current_price)
            obs.append(sma50 / current_price)
        else:
            obs.append(1)
            obs.append(1)
        
        # Support/Resistance distances
        if idx > 20:
            resistance = self.data.iloc[idx-20:idx]['high'].max()
            support = self.data.iloc[idx-20:idx]['low'].min()
            obs.append((resistance - current_price) / current_price if current_price != 0 else 0)
            obs.append((current_price - support) / current_price if current_price != 0 else 0)
        else:
            obs.append(0.05)
            obs.append(0.05)
        
        # ============================================
        # 3. POSITION INFO (5 features)
        # ============================================
        
        obs.append(float(position))                    # Current position (-1, 0, 1)
        obs.append(balance / self.initial_balance)     # Normalized balance
        obs.append(self.consecutive_losses / 10)       # Normalized consecutive losses
        
        if position != 0:
            bars_held = idx - self.entry_idx
            current_pnl = self.calculate_current_pnl(idx)
            obs.append(bars_held / 50)                  # Normalized bars held (max 50)
            obs.append(current_pnl / 100)                # Normalized P&L (max +/-100 pips)
            obs.append(self.entry_price / current_price if current_price != 0 else 1)
        else:
            obs.append(0)
            obs.append(0)
            obs.append(1)
        
        # ============================================
        # 4. MARKET CONTEXT (5 features)
        # ============================================
        
        if idx > 100:
            high_20 = self.data.iloc[idx-20:idx]['high'].max()
            low_20 = self.data.iloc[idx-20:idx]['low'].min()
            obs.append(current['high'] / high_20 if high_20 > 0 else 1)
            obs.append(current['low'] / low_20 if low_20 > 0 else 1)
            obs.append(current_price / self.data.iloc[idx-100:idx]['close'].mean())
        else:
            obs.append(1)
            obs.append(1)
            obs.append(1)
        
        # Volatility regime
        if idx > 100:
            current_atr = atr
            avg_atr = (self.data.iloc[idx-100:idx]['high'] - self.data.iloc[idx-100:idx]['low']).mean()
            obs.append(current_atr / avg_atr if avg_atr > 0 else 1)
        else:
            obs.append(1)
        
        # Time of day (sin/cos encoding)
        hour = 12
        minute = 0
        if hasattr(self.data.index[idx], 'hour'):
            hour = self.data.index[idx].hour
            minute = self.data.index[idx].minute
        time_of_day = (hour * 60 + minute) / (24 * 60)
        obs.append(np.sin(2 * np.pi * time_of_day))
        obs.append(np.cos(2 * np.pi * time_of_day))
        
        # Ensure exactly 25 features (trim or pad)
        if len(obs) > 25:
            obs = obs[:25]
        elif len(obs) < 25:
            obs.extend([0] * (25 - len(obs)))
        
        return np.array(obs, dtype=np.float32)
    
    def run(self, start_idx=1000, end_idx=None):
        """Run backtest with debug and force actions"""
        if end_idx is None:
            end_idx = len(self.data) - 100
        
        logger.info(f"\n🚀 Running backtest from {self.data.index[start_idx]} to {self.data.index[end_idx]}")
        logger.info(f"   Total bars: {end_idx - start_idx}")
        
        # Initialize
        balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_idx = 0
        self.consecutive_losses = 0
        trades = []
        equity_curve = [balance]
        
        # Track actions for debugging
        action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        
        # Progress tracking
        total_bars = end_idx - start_idx
        last_progress = 0
        
        for i in range(start_idx, end_idx):
            # Progress indicator every 10%
            progress = int((i - start_idx) / total_bars * 100)
            if progress >= last_progress + 10:
                logger.info(f"   Progress: {progress}%")
                last_progress = progress
            
            current_price = self.data.iloc[i]['close']
            
            # Get action from model
            obs = self.get_observation(i, self.position, balance)
            action, _ = self.model.predict(obs, deterministic=True)
            
            # ============================================
            # LANGKAH 2: FORCE ACTION UNTUK TEST
            # ============================================
            # Force BUY every 1000 bars starting from step 2000
            if i > start_idx + 2000 and i % 1000 == 0:
                old_action = action
                action = 1  # Force BUY
                logger.info(f"   🔴 FORCED BUY at step {i} (original action: {old_action})")
            
            # Force SELL every 1500 bars starting from step 2500
            if i > start_idx + 2500 and i % 1500 == 0:
                old_action = action
                action = 2  # Force SELL
                logger.info(f"   🔵 FORCED SELL at step {i} (original action: {old_action})")
            # ============================================
            
            # Track action
            action_counts[action] = action_counts.get(action, 0) + 1
            
            # DEBUG: Print first few observations and actions
            if i == start_idx:
                logger.info(f"   🔍 FIRST OBSERVATION at step {i}:")
                logger.info(f"      Action: {action}")
                logger.info(f"      Position: {self.position}")
                logger.info(f"      Price: {current_price:.2f}")
                logger.info(f"      Obs first 5 values: {obs[:5]}")
            
            # DEBUG: Print action distribution every 5000 steps
            if i > start_idx and i % 5000 == 0:
                logger.info(f"   📊 Action distribution at step {i}:")
                logger.info(f"      HOLD (0): {action_counts[0]}")
                logger.info(f"      BUY  (1): {action_counts[1]}")
                logger.info(f"      SELL (2): {action_counts[2]}")
                logger.info(f"      CLOSE(3): {action_counts[3]}")
            
            # Execute action (0=Hold, 1=Buy, 2=Sell, 3=Close)
            if action == 1 and self.position == 0:  # BUY signal
                self.position = 1
                self.entry_price = current_price
                self.entry_idx = i
                logger.info(f"   🟢 BUY at {current_price:.2f} (step {i})")
                
            elif action == 2 and self.position == 0:  # SELL signal
                self.position = -1
                self.entry_price = current_price
                self.entry_idx = i
                logger.info(f"   🔴 SELL at {current_price:.2f} (step {i})")
                
            elif action == 3 and self.position != 0:  # CLOSE signal
                # Calculate P&L
                if self.position == 1:  # Long
                    pnl = (current_price - self.entry_price) * 100
                else:  # Short
                    pnl = (self.entry_price - current_price) * 100
                
                pnl -= self.commission
                balance += pnl
                
                logger.info(f"   ⚪ CLOSE {self.position} at {current_price:.2f} | P&L: {pnl:+.2f}")
                
                if pnl < 0:
                    self.consecutive_losses += 1
                else:
                    self.consecutive_losses = 0
                
                trades.append({
                    'entry_time': self.data.index[self.entry_idx],
                    'exit_time': self.data.index[i],
                    'type': 'LONG' if self.position == 1 else 'SHORT',
                    'entry_price': self.entry_price,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'bars_held': i - self.entry_idx
                })
                
                self.position = 0
            
            # Auto-close based on stop loss/take profit (matching training)
            if self.position != 0:
                current_pnl = self.calculate_current_pnl(i)
                bars_held = i - self.entry_idx
                
                # Take profit at 15 pips (aggressive strategy)
                if current_pnl >= 15:
                    if self.position == 1:
                        pnl = (current_price - self.entry_price) * 100
                    else:
                        pnl = (self.entry_price - current_price) * 100
                    
                    pnl -= self.commission
                    balance += pnl
                    
                    logger.info(f"   ✅ TAKE PROFIT at {current_price:.2f} | P&L: {pnl:+.2f}")
                    
                    if pnl < 0:
                        self.consecutive_losses += 1
                    else:
                        self.consecutive_losses = 0
                    
                    trades.append({
                        'entry_time': self.data.index[self.entry_idx],
                        'exit_time': self.data.index[i],
                        'type': 'LONG' if self.position == 1 else 'SHORT',
                        'entry_price': self.entry_price,
                        'exit_price': current_price,
                        'pnl': pnl,
                        'bars_held': bars_held,
                        'reason': 'take_profit'
                    })
                    self.position = 0
                
                # Stop loss at -22.5 pips (1.5x target)
                elif current_pnl <= -22.5:
                    if self.position == 1:
                        pnl = (current_price - self.entry_price) * 100
                    else:
                        pnl = (self.entry_price - current_price) * 100
                    
                    pnl -= self.commission
                    balance += pnl
                    
                    logger.info(f"   ❌ STOP LOSS at {current_price:.2f} | P&L: {pnl:+.2f}")
                    
                    self.consecutive_losses += 1
                    
                    trades.append({
                        'entry_time': self.data.index[self.entry_idx],
                        'exit_time': self.data.index[i],
                        'type': 'LONG' if self.position == 1 else 'SHORT',
                        'entry_price': self.entry_price,
                        'exit_price': current_price,
                        'pnl': pnl,
                        'bars_held': bars_held,
                        'reason': 'stop_loss'
                    })
                    self.position = 0
                
                # Max hold time (24 bars = 2 hours for aggressive)
                elif bars_held >= 24:
                    if self.position == 1:
                        pnl = (current_price - self.entry_price) * 100
                    else:
                        pnl = (self.entry_price - current_price) * 100
                    
                    pnl -= self.commission
                    balance += pnl
                    
                    logger.info(f"   ⏰ TIMEOUT at {current_price:.2f} | P&L: {pnl:+.2f}")
                    
                    if pnl < 0:
                        self.consecutive_losses += 1
                    else:
                        self.consecutive_losses = 0
                    
                    trades.append({
                        'entry_time': self.data.index[self.entry_idx],
                        'exit_time': self.data.index[i],
                        'type': 'LONG' if self.position == 1 else 'SHORT',
                        'entry_price': self.entry_price,
                        'exit_price': current_price,
                        'pnl': pnl,
                        'bars_held': bars_held,
                        'reason': 'timeout'
                    })
                    self.position = 0
            
            # Record equity
            if self.position != 0:
                unrealized = self.calculate_current_pnl(i)
                equity_curve.append(balance + unrealized)
            else:
                equity_curve.append(balance)
        
        # Final action distribution
        logger.info(f"\n📊 FINAL ACTION DISTRIBUTION:")
        logger.info(f"   HOLD (0): {action_counts[0]} ({action_counts[0]/total_bars*100:.1f}%)")
        logger.info(f"   BUY  (1): {action_counts[1]} ({action_counts[1]/total_bars*100:.1f}%)")
        logger.info(f"   SELL (2): {action_counts[2]} ({action_counts[2]/total_bars*100:.1f}%)")
        logger.info(f"   CLOSE(3): {action_counts[3]} ({action_counts[3]/total_bars*100:.1f}%)")
        
        # Close any remaining position at the end
        if self.position != 0:
            current_price = self.data.iloc[end_idx]['close']
            if self.position == 1:
                pnl = (current_price - self.entry_price) * 100
            else:
                pnl = (self.entry_price - current_price) * 100
            pnl -= self.commission
            balance += pnl
            trades.append({
                'entry_time': self.data.index[self.entry_idx],
                'exit_time': self.data.index[end_idx],
                'type': 'LONG' if self.position == 1 else 'SHORT',
                'entry_price': self.entry_price,
                'exit_price': current_price,
                'pnl': pnl,
                'bars_held': end_idx - self.entry_idx,
                'reason': 'end_of_test'
            })
        
        # Calculate metrics
        self.calculate_metrics(balance, trades, equity_curve)
        
        return self.results
    
    def calculate_metrics(self, final_balance, trades, equity_curve):
        """Calculate performance metrics"""
        
        total_pnl = final_balance - self.initial_balance
        total_return = (total_pnl / self.initial_balance) * 100
        
        # Trade statistics
        if trades:
            df_trades = pd.DataFrame(trades)
            win_trades = df_trades[df_trades['pnl'] > 0]
            loss_trades = df_trades[df_trades['pnl'] < 0]
            
            win_rate = len(win_trades) / len(trades) * 100 if len(trades) > 0 else 0
            avg_win = win_trades['pnl'].mean() if len(win_trades) > 0 else 0
            avg_loss = loss_trades['pnl'].mean() if len(loss_trades) > 0 else 0
            
            # Profit factor
            total_wins = win_trades['pnl'].sum() if len(win_trades) > 0 else 0
            total_losses = abs(loss_trades['pnl'].sum()) if len(loss_trades) > 0 else 0
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
            
            # Max consecutive wins/losses
            df_trades['win'] = df_trades['pnl'] > 0
            win_streaks = (df_trades['win'].astype(int).groupby((df_trades['win'] != df_trades['win'].shift()).cumsum()).cumsum())
            loss_streaks = ((~df_trades['win']).astype(int).groupby((df_trades['win'] == df_trades['win'].shift()).cumsum()).cumsum())
            
            max_consec_wins = win_streaks.max() if len(win_streaks) > 0 else 0
            max_consec_losses = loss_streaks.max() if len(loss_streaks) > 0 else 0
            
        else:
            win_rate = avg_win = avg_loss = profit_factor = max_consec_wins = max_consec_losses = 0
        
        # Drawdown
        equity_series = pd.Series(equity_curve)
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max * 100
        max_drawdown = drawdown.min()
        
        # Sharpe ratio (simplified)
        returns = pd.Series(equity_curve).pct_change().dropna()
        if len(returns) > 0 and returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252 * 288)  # 5-min data
        else:
            sharpe = 0
        
        # Store results
        self.results = {
            'initial_balance': self.initial_balance,
            'final_balance': final_balance,
            'total_pnl': total_pnl,
            'total_return': total_return,
            'total_trades': len(trades),
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'max_consecutive_wins': int(max_consec_wins) if 'max_consec_wins' in locals() else 0,
            'max_consecutive_losses': int(max_consec_losses) if 'max_consec_losses' in locals() else 0,
            'trades': trades,
            'equity_curve': equity_curve
        }
    
    def print_results(self):
        """Print backtest results in formatted table"""
        r = self.results
        
        logger.info("\n" + "="*70)
        logger.info("📊 BACKTEST RESULTS - ABOSAMA BOT DRL")
        logger.info("="*70)
        logger.info(f"\n💰 ACCOUNT SUMMARY:")
        logger.info(f"   Initial Balance:  ${r['initial_balance']:,.2f}")
        logger.info(f"   Final Balance:    ${r['final_balance']:,.2f}")
        logger.info(f"   Total P&L:        ${r['total_pnl']:,.2f} ({r['total_return']:+.2f}%)")
        
        logger.info(f"\n📈 TRADING STATISTICS:")
        logger.info(f"   Total Trades:     {r['total_trades']}")
        logger.info(f"   Win Rate:         {r['win_rate']:.1f}%")
        logger.info(f"   Avg Win:          ${r['avg_win']:.2f}")
        logger.info(f"   Avg Loss:         ${r['avg_loss']:.2f}")
        logger.info(f"   Profit Factor:    {r['profit_factor']:.2f}")
        
        logger.info(f"\n📉 RISK METRICS:")
        logger.info(f"   Max Drawdown:     {r['max_drawdown']:.2f}%")
        logger.info(f"   Sharpe Ratio:     {r['sharpe_ratio']:.2f}")
        logger.info(f"   Max Consec Wins:  {r['max_consecutive_wins']}")
        logger.info(f"   Max Consec Losses: {r['max_consecutive_losses']}")
        
        # Recent trades
        if r['trades']:
            logger.info(f"\n🔄 RECENT TRADES (last 5):")
            for trade in r['trades'][-5:]:
                reason = trade.get('reason', 'signal')
                logger.info(f"   {trade['exit_time']} | {trade['type']:4} | "
                          f"Entry: ${trade['entry_price']:.2f} | "
                          f"Exit: ${trade['exit_price']:.2f} | "
                          f"P&L: ${trade['pnl']:+.2f} | {reason}")
        
        logger.info("\n" + "="*70)
    
    def plot_results(self, save_path=None):
        """Plot equity curve and drawdown"""
        if not self.results:
            logger.warning("No results to plot. Run backtest first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Equity curve
        equity = self.results['equity_curve']
        ax1.plot(equity, color='blue', linewidth=1)
        ax1.set_title('ABOSAMA Bot DRL - Equity Curve')
        ax1.set_ylabel('Balance ($)')
        ax1.grid(True, alpha=0.3)
        
        # Add horizontal line at initial balance
        ax1.axhline(y=self.initial_balance, color='gray', linestyle='--', alpha=0.5)
        
        # Drawdown
        equity_series = pd.Series(equity)
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max * 100
        
        ax2.fill_between(range(len(drawdown)), 0, drawdown, color='red', alpha=0.3)
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Time (5-min bars)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"📊 Chart saved: {save_path}")
        else:
            plt.show()

def main():
    parser = argparse.ArgumentParser(description='ABOSAMA Bot DRL - Backtest')
    parser.add_argument('model', type=str, help='Path to trained model')
    parser.add_argument('--data', type=str, default='data/XAUUSD_M5.csv',
                       help='Path to XAUUSD data')
    parser.add_argument('--balance', type=float, default=10000,
                       help='Initial balance')
    parser.add_argument('--plot', action='store_true',
                       help='Plot equity curve')
    parser.add_argument('--save', type=str, default=None,
                       help='Save plot to file')
    
    args = parser.parse_args()
    
    # Run backtest
    engine = BacktestEngine(
        model_path=args.model,
        data_path=args.data,
        initial_balance=args.balance
    )
    
    engine.run()
    engine.print_results()
    
    if args.plot or args.save:
        engine.plot_results(save_path=args.save)

if __name__ == "__main__":
    main()