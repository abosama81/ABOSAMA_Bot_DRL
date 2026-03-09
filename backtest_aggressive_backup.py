"""
ABOSAMA Bot DRL - Professional Backtest Script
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
        
        # Load data
        self.load_data()
        
        # Backtest results
        self.results = {}
        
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
            logger.info(f"   Date range: {df.index[0]} to {df.index[-1]}")
            logger.info(f"   Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
            
            self.data = df
            
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            sys.exit(1)
    
    def get_observation(self, idx, position, balance):
        """Create observation vector for model"""
        # Simple but effective features
        obs = [
            self.data.iloc[idx]['close'],           # Current price
            self.data.iloc[idx]['high'] - self.data.iloc[idx]['low'],  # Volatility
            self.data.iloc[idx]['volume'],          # Volume
            position,                                 # Current position (-1,0,1)
            balance / self.initial_balance,          # Normalized balance
        ]
        
        # Add price changes
        for i in range(1, 6):
            if idx - i >= 0:
                obs.append(self.data.iloc[idx]['close'] - self.data.iloc[idx-i]['close'])
            else:
                obs.append(0)
        
        # Add technical indicators (simplified)
        if idx > 20:
            sma20 = self.data.iloc[idx-20:idx]['close'].mean()
            obs.append(self.data.iloc[idx]['close'] - sma20)  # Distance from SMA
        else:
            obs.append(0)
        
        # Pad to 20 features (model expectation)
        while len(obs) < 20:
            obs.append(0)
        
        return np.array(obs, dtype=np.float32)
    
    def run(self, start_idx=1000, end_idx=None):
        """Run backtest"""
        if end_idx is None:
            end_idx = len(self.data) - 100
        
        logger.info(f"\n🚀 Running backtest from {self.data.index[start_idx]} to {self.data.index[end_idx]}")
        logger.info(f"   Total bars: {end_idx - start_idx}")
        
        # Initialize
        balance = self.initial_balance
        position = 0  # -1=short, 0=flat, 1=long
        entry_price = 0
        entry_idx = 0
        trades = []
        equity_curve = [balance]
        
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
            obs = self.get_observation(i, position, balance)
            action, _ = self.model.predict(obs, deterministic=True)
            
            # Execute action
            if action == 1 and position == 0:  # BUY signal
                position = 1
                entry_price = current_price
                entry_idx = i
                
            elif action == 2 and position == 0:  # SELL signal
                position = -1
                entry_price = current_price
                entry_idx = i
                
            elif action == 0 and position != 0:  # CLOSE signal
                # Calculate P&L
                if position == 1:  # Long
                    pnl = (current_price - entry_price) * 100  # Convert to pips
                else:  # Short
                    pnl = (entry_price - current_price) * 100
                
                # Subtract commission
                pnl -= self.commission
                
                # Update balance
                balance += pnl
                
                # Record trade
                trades.append({
                    'entry_time': self.data.index[entry_idx],
                    'exit_time': self.data.index[i],
                    'type': 'LONG' if position == 1 else 'SHORT',
                    'entry_price': entry_price,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'bars_held': i - entry_idx
                })
                
                # Reset position
                position = 0
            
            # Record equity
            if position != 0:
                # Unrealized P&L
                if position == 1:  # Long
                    unrealized = (current_price - entry_price) * 100
                else:  # Short
                    unrealized = (entry_price - current_price) * 100
                equity_curve.append(balance + unrealized)
            else:
                equity_curve.append(balance)
        
        # Close any remaining position at the end
        if position != 0:
            current_price = self.data.iloc[end_idx]['close']
            if position == 1:
                pnl = (current_price - entry_price) * 100
            else:
                pnl = (entry_price - current_price) * 100
            pnl -= self.commission
            balance += pnl
            trades.append({
                'entry_time': self.data.index[entry_idx],
                'exit_time': self.data.index[end_idx],
                'type': 'LONG' if position == 1 else 'SHORT',
                'entry_price': entry_price,
                'exit_price': current_price,
                'pnl': pnl,
                'bars_held': end_idx - entry_idx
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
            
            win_rate = len(win_trades) / len(trades) * 100
            avg_win = win_trades['pnl'].mean() if len(win_trades) > 0 else 0
            avg_loss = loss_trades['pnl'].mean() if len(loss_trades) > 0 else 0
            profit_factor = abs(win_trades['pnl'].sum() / loss_trades['pnl'].sum()) if len(loss_trades) > 0 and loss_trades['pnl'].sum() != 0 else float('inf')
            
            # Max consecutive wins/losses
            df_trades['win'] = df_trades['pnl'] > 0
            max_consec_wins = (df_trades['win'].astype(int).groupby((df_trades['win'] != df_trades['win'].shift()).cumsum()).cumsum()).max()
            max_consec_losses = ((~df_trades['win']).astype(int).groupby((df_trades['win'] == df_trades['win'].shift()).cumsum()).cumsum()).max()
        else:
            win_rate = avg_win = avg_loss = profit_factor = max_consec_wins = max_consec_losses = 0
        
        # Drawdown
        equity_series = pd.Series(equity_curve)
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max * 100
        max_drawdown = drawdown.min()
        
        # Sharpe ratio (simplified)
        returns = pd.Series(equity_curve).pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252 * 288) if returns.std() > 0 else 0  # 5-min data
        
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
            'max_consecutive_wins': max_consec_wins,
            'max_consecutive_losses': max_consec_losses,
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
                logger.info(f"   {trade['exit_time']} | {trade['type']:4} | "
                          f"Entry: ${trade['entry_price']:.2f} | "
                          f"Exit: ${trade['exit_price']:.2f} | "
                          f"P&L: ${trade['pnl']:+.2f}")
        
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
        ax2.set_xlabel('Time (bars)')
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