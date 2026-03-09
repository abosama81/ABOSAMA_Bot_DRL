"""
ABOSAMA Bot DRL - REAL TRAINING with Enhanced Reward System
Khas untuk XAUUSD M5 - Aktif Trading dengan Risk Management
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
from datetime import datetime
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================
# IMPROVED TRADING ENVIRONMENT
# ============================================

class XAUUSDTradingEnv(gym.Env):
    """
    Custom Trading Environment untuk XAUUSD M5
    Dengan Enhanced Reward System untuk Aktif Trading
    """
    
    def __init__(self, data_path="data", **kwargs):
        super().__init__()
        
        # Action space: 0=Hold, 1=Buy, 2=Sell, 3=Close
        self.action_space = spaces.Discrete(4)
        
        # Observation space: 25 features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32
        )
        
        # Load data
        self.data = self.load_all_data(data_path)
        self.current_step = 0
        self.initial_balance = 10000
        self.balance = self.initial_balance
        self.position = 0  # 0=no position, 1=long, -1=short
        self.entry_price = 0
        self.entry_step = 0
        self.trades = []
        self.consecutive_losses = 0
        self.daily_trades = 0
        self.last_day = None
        
        # Trading parameters
        self.max_position_size = 1.0
        self.min_pips_target = 20
        self.max_bars_hold = 48  # 4 jam (48 * 5min = 240min = 4 jam)
        self.risk_per_trade = 0.02  # 2% risk per trade
        
        logger.info(f"✅ Environment initialized with {len(self.data)} steps")
        logger.info(f"   Trading params: Target {self.min_pips_target}pips, Max hold {self.max_bars_hold} bars")
    
    def load_all_data(self, data_path):
        """Load all XAUUSD and macro data"""
        
        # Load XAUUSD M5
        m5_path = os.path.join(data_path, "XAUUSD_M5.csv")
        df_m5 = pd.read_csv(m5_path)
        df_m5['datetime'] = pd.to_datetime(df_m5['datetime'])
        df_m5 = df_m5.set_index('datetime')
        
        # Calculate technical indicators
        df_m5 = self.add_technical_indicators(df_m5)
        
        logger.info(f"   Data shape: {df_m5.shape}")
        logger.info(f"   Features: {list(df_m5.columns)}")
        
        return df_m5
    
    def add_technical_indicators(self, df):
        """Add technical indicators for better features"""
        
        # Price changes
        df['price_change'] = df['close'].pct_change()
        df['price_range'] = (df['high'] - df['low']) / df['close']
        
        # Moving averages
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + 2 * bb_std
        df['bb_lower'] = df['bb_middle'] - 2 * bb_std
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR for volatility
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(window=14).mean()
        
        # Volume indicators
        df['volume_ratio'] = df['volume'] / df['volume'].rolling(window=20).mean()
        
        # Support and Resistance levels (simplified)
        df['resistance'] = df['high'].rolling(window=20).max()
        df['support'] = df['low'].rolling(window=20).min()
        df['distance_to_resistance'] = (df['resistance'] - df['close']) / df['close']
        df['distance_to_support'] = (df['close'] - df['support']) / df['close']
        
        # Fill NaN values
        df = df.fillna(0)
        
        return df
    
    def reset(self, seed=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        # Random start point (avoid beginning where indicators are NaN)
        min_start = 500
        max_start = len(self.data) - 1000
        self.current_step = np.random.randint(min_start, max_start)
        
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.trades = []
        self.consecutive_losses = 0
        self.daily_trades = 0
        
        return self._get_observation(), {}
    
    def _get_observation(self):
        """Get current observation with 25 features"""
        obs = []
        idx = self.current_step
        
        # Price data (5 features)
        obs.append(self.data.iloc[idx]['close'])
        obs.append(self.data.iloc[idx]['high'])
        obs.append(self.data.iloc[idx]['low'])
        obs.append(self.data.iloc[idx]['volume'])
        obs.append(self.data.iloc[idx]['atr'])
        
        # Technical indicators (10 features)
        obs.append(self.data.iloc[idx]['rsi'] / 100)  # Normalize RSI
        obs.append(self.data.iloc[idx]['macd_hist'])
        obs.append(self.data.iloc[idx]['bb_position'])
        obs.append(self.data.iloc[idx]['bb_width'])
        obs.append(self.data.iloc[idx]['volume_ratio'])
        obs.append(self.data.iloc[idx]['sma_20'] / self.data.iloc[idx]['close'])
        obs.append(self.data.iloc[idx]['sma_50'] / self.data.iloc[idx]['close'])
        obs.append(self.data.iloc[idx]['distance_to_resistance'])
        obs.append(self.data.iloc[idx]['distance_to_support'])
        obs.append(self.data.iloc[idx]['price_range'])
        
        # Position info (5 features)
        obs.append(self.position)  # Current position
        obs.append(self.balance / self.initial_balance)  # Normalized balance
        obs.append(self.consecutive_losses / 10)  # Normalized consecutive losses
        
        if self.position != 0:
            bars_held = self.current_step - self.entry_step
            current_pnl = self._calculate_current_pnl()
            obs.append(bars_held / self.max_bars_hold)  # Normalized bars held
            obs.append(current_pnl / 100)  # Normalized P&L
            obs.append(self.entry_price / self.data.iloc[idx]['close'])  # Entry ratio
        else:
            obs.append(0)
            obs.append(0)
            obs.append(0)
        
        # Market context (5 features)
        obs.append(self.data.iloc[idx]['high'] / self.data.iloc[idx-20:idx]['high'].max() if idx > 20 else 1)
        obs.append(self.data.iloc[idx]['low'] / self.data.iloc[idx-20:idx]['low'].min() if idx > 20 else 1)
        obs.append(self.data.iloc[idx]['close'] / self.data.iloc[idx-100:idx]['close'].mean() if idx > 100 else 1)
        
        # Volatility regime
        current_atr = self.data.iloc[idx]['atr']
        avg_atr = self.data.iloc[idx-100:idx]['atr'].mean() if idx > 100 else current_atr
        obs.append(current_atr / avg_atr if avg_atr > 0 else 1)
        
        # Time of day (sin/cos encoding for cyclical)
        if hasattr(self.data.index[idx], 'hour'):
            hour = self.data.index[idx].hour
            minute = self.data.index[idx].minute
            time_of_day = (hour * 60 + minute) / (24 * 60)
            obs.append(np.sin(2 * np.pi * time_of_day))
            obs.append(np.cos(2 * np.pi * time_of_day))
        else:
            obs.append(0)
            obs.append(0)
        
        return np.array(obs[:25], dtype=np.float32)  # Ensure exactly 25 features
    
    def _calculate_current_pnl(self):
        """Calculate current unrealized P&L in pips"""
        if self.position == 0:
            return 0
        
        current_price = self.data.iloc[self.current_step]['close']
        
        if self.position == 1:  # Long
            return (current_price - self.entry_price) * 100
        else:  # Short
            return (self.entry_price - current_price) * 100
    
    def step(self, action):
        """Execute action with enhanced reward system"""
        
        current_price = self.data.iloc[self.current_step]['close']
        current_atr = self.data.iloc[self.current_step]['atr']
        
        # Initialize reward
        reward = 0
        done = False
        info = {}
        
        # ============================================
        # ENHANCED REWARD SYSTEM
        # ============================================
        
        # Action 0: HOLD - small penalty to encourage trading
        if action == 0:
            reward -= 0.1
        
        # Action 1: BUY
        elif action == 1:
            if self.position == 0:  # Open long
                self.position = 1
                self.entry_price = current_price
                self.entry_step = self.current_step
                reward -= 0.5  # Entry cost
                logger.debug(f"BUY at {current_price:.2f}")
            
            elif self.position == 1:  # Already long - penalty
                reward -= 0.2
            
            elif self.position == -1:  # Was short - close and reverse
                # Close short first
                pnl = self._calculate_current_pnl()
                reward += pnl / 10
                self.balance += pnl
                
                # Record trade
                self.trades.append({
                    'type': 'SHORT',
                    'entry': self.entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'bars': self.current_step - self.entry_step
                })
                
                # Open long
                self.position = 1
                self.entry_price = current_price
                self.entry_step = self.current_step
                reward -= 1.0  # Higher cost for reversal
        
        # Action 2: SELL
        elif action == 2:
            if self.position == 0:  # Open short
                self.position = -1
                self.entry_price = current_price
                self.entry_step = self.current_step
                reward -= 0.5  # Entry cost
                logger.debug(f"SELL at {current_price:.2f}")
            
            elif self.position == -1:  # Already short - penalty
                reward -= 0.2
            
            elif self.position == 1:  # Was long - close and reverse
                # Close long first
                pnl = self._calculate_current_pnl()
                reward += pnl / 10
                self.balance += pnl
                
                # Record trade
                self.trades.append({
                    'type': 'LONG',
                    'entry': self.entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'bars': self.current_step - self.entry_step
                })
                
                # Open short
                self.position = -1
                self.entry_price = current_price
                self.entry_step = self.current_step
                reward -= 1.0  # Higher cost for reversal
        
        # Action 3: CLOSE position
        elif action == 3 and self.position != 0:
            # Calculate P&L
            pnl = self._calculate_current_pnl()
            
            # ENHANCED REWARD based on P&L
            if pnl > 0:
                # Profit - positive reward
                if pnl >= self.min_pips_target:
                    reward += pnl / 5  # Full reward for hitting target
                    self.consecutive_losses = 0
                else:
                    reward += pnl / 10  # Partial reward for small profit
            else:
                # Loss - penalty but scaled
                reward += pnl / 8  # Negative reward for loss
                self.consecutive_losses += 1
            
            # Update balance
            self.balance += pnl
            
            # Record trade
            trade_type = 'LONG' if self.position == 1 else 'SHORT'
            self.trades.append({
                'type': trade_type,
                'entry': self.entry_price,
                'exit': current_price,
                'pnl': pnl,
                'bars': self.current_step - self.entry_step,
                'atr_entry': current_atr
            })
            
            # Penalty for holding too long
            bars_held = self.current_step - self.entry_step
            if bars_held > self.max_bars_hold:
                reward -= 1.0
            
            # Reset position
            self.position = 0
            
            logger.debug(f"CLOSE {trade_type} at {current_price:.2f} | P&L: {pnl:.2f}")
        
        # ============================================
        # AUTO-CLOSE based on conditions
        # ============================================
        
        if self.position != 0:
            pnl = self._calculate_current_pnl()
            bars_held = self.current_step - self.entry_step
            
            # Take profit at target
            if pnl >= self.min_pips_target:
                reward += pnl / 5
                self.balance += pnl
                self.trades.append({
                    'type': 'LONG' if self.position == 1 else 'SHORT',
                    'entry': self.entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'bars': bars_held,
                    'reason': 'take_profit'
                })
                self.position = 0
                self.consecutive_losses = 0
            
            # Stop loss
            elif pnl <= -self.min_pips_target * 1.5:  # 30 pips stop loss
                reward += pnl / 5  # Negative reward
                self.balance += pnl
                self.trades.append({
                    'type': 'LONG' if self.position == 1 else 'SHORT',
                    'entry': self.entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'bars': bars_held,
                    'reason': 'stop_loss'
                })
                self.position = 0
                self.consecutive_losses += 1
            
            # Max hold time
            elif bars_held >= self.max_bars_hold:
                reward += pnl / 10  # Smaller reward/penalty
                self.balance += pnl
                self.trades.append({
                    'type': 'LONG' if self.position == 1 else 'SHORT',
                    'entry': self.entry_price,
                    'exit': current_price,
                    'pnl': pnl,
                    'bars': bars_held,
                    'reason': 'timeout'
                })
                self.position = 0
        
        # ============================================
        # MOVE TO NEXT STEP
        # ============================================
        
        self.current_step += 1
        
        # Check if episode is done
        if self.current_step >= len(self.data) - 100:
            done = True
            
            # Close any open position
            if self.position != 0:
                pnl = self._calculate_current_pnl()
                self.balance += pnl
                self.trades.append({
                    'type': 'LONG' if self.position == 1 else 'SHORT',
                    'entry': self.entry_price,
                    'exit': self.data.iloc[self.current_step-1]['close'],
                    'pnl': pnl,
                    'bars': self.current_step - self.entry_step,
                    'reason': 'end_of_episode'
                })
        
        # Get observation
        obs = self._get_observation()
        
        # Additional info for logging
        info = {
            'balance': self.balance,
            'position': self.position,
            'trades': len(self.trades),
            'pnl': self.balance - self.initial_balance
        }
        
        return obs, reward, done, False, info
    
    def render(self):
        """Render the environment"""
        print(f"Step: {self.current_step}, Balance: ${self.balance:.2f}, Position: {self.position}")

# ============================================
# MAIN TRAINING FUNCTION
# ============================================

class RewardCallback(EvalCallback):
    """Custom callback untuk monitor reward"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_reward = -np.inf
    
    def _on_step(self) -> bool:
        if self.evaluations_results:
            current_reward = self.evaluations_results[-1][0]
            if current_reward > self.best_reward:
                self.best_reward = current_reward
                logger.info(f"🎯 New best reward: {self.best_reward:.2f}")
        return True

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='ABOSAMA Bot DRL - Enhanced Training')
    parser.add_argument('--algo', type=str, default='ppo', choices=['ppo'],
                        help='Reinforcement Learning algorithm')
    parser.add_argument('--timesteps', type=int, default=100000,
                        help='Number of timesteps to train')
    parser.add_argument('--strategy', type=str, default='standard',
                        choices=['standard', 'aggressive', 'swing'],
                        help='Trading strategy')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("🤖 ABOSAMA BOT DRL - ENHANCED TRAINING STARTED")
    logger.info("=" * 70)
    logger.info(f"📊 Algorithm: {args.algo}")
    logger.info(f"⏱️  Timesteps: {args.timesteps:,}")
    logger.info(f"📈 Strategy: {args.strategy}")
    logger.info("=" * 70)
    
    # Adjust parameters based on strategy
    if args.strategy == 'aggressive':
        min_pips = 15
        max_bars = 24  # 2 jam
    elif args.strategy == 'swing':
        min_pips = 40
        max_bars = 96  # 8 jam
    else:  # standard
        min_pips = 20
        max_bars = 48  # 4 jam
    
    logger.info(f"🎯 Strategy parameters:")
    logger.info(f"   Min target: {min_pips} pips")
    logger.info(f"   Max hold: {max_bars} bars ({max_bars*5} minutes)")
    
    # Check data
    data_dir = "data"
    if not os.path.exists(os.path.join(data_dir, "XAUUSD_M5.csv")):
        logger.error("❌ XAUUSD_M5.csv not found!")
        return False
    
    # Create environment
    logger.info("\n🔧 Creating trading environment...")
    
    def make_env():
        env = XAUUSDTradingEnv(data_dir)
        # Override strategy parameters
        env.min_pips_target = min_pips
        env.max_bars_hold = max_bars
        return Monitor(env)
    
    env = DummyVecEnv([make_env])
    
    # Create model with optimized hyperparameters
    logger.info("\n🧠 Creating PPO model with enhanced settings...")
    
    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_sde=False,
        tensorboard_log="./tensorboard/"
    )
    
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("tensorboard", exist_ok=True)
    
    # Setup callback
    eval_env = DummyVecEnv([make_env])
    callback = RewardCallback(
        eval_env,
        best_model_save_path="./models/best/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    # Train
    logger.info(f"\n🚀 Training PPO for {args.timesteps:,} timesteps...")
    logger.info("   Enhanced reward system active")
    logger.info("   Progress will be shown every 2048 steps")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            tb_log_name=f"PPO_{args.strategy}_enhanced",
            reset_num_timesteps=False,
            progress_bar=True
        )
        
        # Save final model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"models/ppo_{args.strategy}_enhanced_{timestamp}.zip"
        model.save(model_path)
        
        logger.info(f"\n✅ Training completed!")
        logger.info(f"💾 Model saved: {model_path}")
        
        # Save final environment state
        logger.info("\n📊 Final Stats:")
        logger.info(f"   Total timesteps: {args.timesteps:,}")
        logger.info(f"   Model size: {os.path.getsize(model_path) / 1024:.1f} KB")
        logger.info(f"   Best reward: {callback.best_reward:.2f}")
        
        # Print sample trades from last episode
        if hasattr(env.envs[0].env, 'trades'):
            trades = env.envs[0].env.trades
            if trades:
                logger.info(f"\n🔄 Sample trades from last episode:")
                for i, trade in enumerate(trades[-5:]):
                    logger.info(f"   {trade['type']} | Entry: ${trade['entry']:.2f} | "
                              f"Exit: ${trade['exit']:.2f} | P&L: ${trade['pnl']:.2f} | "
                              f"Bars: {trade['bars']}")
        
        logger.info("\n" + "=" * 70)
        logger.info("✅✅✅ ENHANCED TRAINING COMPLETED SUCCESSFULLY! ✅✅✅")
        logger.info("=" * 70)
        logger.info("\n📊 Next steps:")
        logger.info(f"   python backtest.py {model_path} --plot")
        logger.info("   tensorboard --logdir ./tensorboard/")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        logger.error("\n❌ Training failed. Please check errors above.")
        exit(1)