"""
XAUUSD M1 to Multiple Timeframes Resampler
KHAS UNTUK FORMAT EXPORT METATRADER 5 (tab separated)
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = "data"
M1_FILE = os.path.join(DATA_DIR, "XAUUSD_M1.csv")

# Timeframe configurations
TIMEFRAMES = {
    'M5': '5min',
    'M15': '15min',
    'H1': '1h',
    'H4': '4h',
    'D1': '1D'
}

def load_m1_data():
    """Load M1 data from MT5 CSV file (tab separated)"""
    logger.info("=" * 70)
    logger.info("🚀 RESAMPLING M1 DATA TO ALL TIMEFRAMES")
    logger.info("=" * 70)
    
    if not os.path.exists(M1_FILE):
        logger.error(f"❌ M1 file not found: {M1_FILE}")
        logger.error("Please export XAUUSD_M1.csv from MT5 first")
        return None
    
    logger.info(f"📥 Loading M1 data from {M1_FILE}...")
    
    try:
        # Read the file with tab separator
        df = pd.read_csv(M1_FILE, sep='\t', header=0)
        
        logger.info(f"   ✅ Raw data loaded: {len(df)} rows")
        logger.info(f"   📋 Original columns: {list(df.columns)}")
        
        # Clean column names (remove any tabs or special characters)
        df.columns = [col.strip().replace('\t', '') for col in df.columns]
        logger.info(f"   📋 Cleaned columns: {list(df.columns)}")
        
        # Create datetime column from DATE and TIME
        date_col = None
        time_col = None
        
        for col in df.columns:
            col_upper = col.upper()
            if 'DATE' in col_upper:
                date_col = col
            elif 'TIME' in col_upper:
                time_col = col
        
        if date_col and time_col:
            logger.info(f"   📅 Using '{date_col}' and '{time_col}' for datetime")
            
            # Convert to string first to ensure proper formatting
            df[date_col] = df[date_col].astype(str)
            df[time_col] = df[time_col].astype(str)
            
            # Combine date and time
            df['datetime'] = pd.to_datetime(df[date_col] + ' ' + df[time_col])
            logger.info(f"   ✅ Datetime range: {df['datetime'].min()} to {df['datetime'].max()}")
        else:
            logger.error("❌ Could not find DATE and TIME columns")
            return None
        
        # Set datetime as index
        df.set_index('datetime', inplace=True)
        df.sort_index(inplace=True)
        
        # Find OHLCV columns
        column_map = {}
        for col in df.columns:
            col_upper = col.upper()
            if 'OPEN' in col_upper:
                column_map[col] = 'open'
            elif 'HIGH' in col_upper:
                column_map[col] = 'high'
            elif 'LOW' in col_upper:
                column_map[col] = 'low'
            elif 'CLOSE' in col_upper:
                column_map[col] = 'close'
            elif 'VOL' in col_upper and 'TICKVOL' not in col_upper:
                column_map[col] = 'volume'
        
        logger.info(f"   🔍 Column mapping: {column_map}")
        
        # Rename columns
        if column_map:
            df.rename(columns=column_map, inplace=True)
        
        # Check if we have all required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            logger.warning(f"   ⚠️ Missing columns: {missing_cols}")
            # Try to create volume from TICKVOL if needed
            if 'volume' in missing_cols:
                for col in df.columns:
                    if 'TICKVOL' in col.upper():
                        df['volume'] = pd.to_numeric(df[col], errors='coerce')
                        logger.info(f"   ✅ Created volume from {col}")
                        missing_cols.remove('volume')
                        break
        
        if missing_cols:
            logger.error(f"❌ Still missing required columns: {missing_cols}")
            return None
        
        # Convert to numeric
        for col in required_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Select only required columns
        df = df[required_cols]
        
        # Remove any rows with NaN
        df = df.dropna()
        
        # Final stats
        logger.info(f"   ✅ Final data: {len(df):,} M1 bars")
        logger.info(f"   📅 Date range: {df.index[0]} to {df.index[-1]}")
        logger.info(f"   📊 Price range: {df['low'].min():.2f} - {df['high'].max():.2f}")
        logger.info(f"   💰 Current price: {df['close'].iloc[-1]:.2f}")
        
        return df
        
    except Exception as e:
        logger.error(f"❌ Error loading M1 data: {e}")
        import traceback
        traceback.print_exc()
        return None

def resample_timeframe(df, tf_name, tf_freq):
    """Resample data to specific timeframe"""
    logger.info(f"\n📊 Resampling to {tf_name} ({tf_freq})...")
    
    try:
        # Resample the data
        resampled = df.resample(tf_freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        # Drop any rows with NaN
        resampled = resampled.dropna()
        
        # Reset index to have datetime as column
        resampled.reset_index(inplace=True)
        resampled.rename(columns={'index': 'datetime'}, inplace=True)
        
        logger.info(f"   ✅ {tf_name}: {len(resampled):,} bars")
        logger.info(f"      Range: {resampled['datetime'].iloc[0]} to {resampled['datetime'].iloc[-1]}")
        
        # Show sample
        logger.info(f"      First 3 bars:")
        for i in range(min(3, len(resampled))):
            row = resampled.iloc[i]
            logger.info(f"      {row['datetime']} - O:{row['open']:.2f} H:{row['high']:.2f} L:{row['low']:.2f} C:{row['close']:.2f}")
        
        return resampled
        
    except Exception as e:
        logger.error(f"   ❌ Error resampling to {tf_name}: {e}")
        return None

def save_to_csv(df, tf_name):
    """Save resampled data to CSV"""
    output_file = os.path.join(DATA_DIR, f"XAUUSD_{tf_name}.csv")
    
    try:
        df.to_csv(output_file, index=False)
        file_size = os.path.getsize(output_file) / 1024  # KB
        logger.info(f"   💾 Saved: {output_file} ({file_size:.1f} KB)")
        return True
    except Exception as e:
        logger.error(f"   ❌ Error saving {output_file}: {e}")
        return False

def main():
    """Main function"""
    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Load M1 data
    df_m1 = load_m1_data()
    if df_m1 is None:
        logger.error("\n❌ Failed to load M1 data. Exiting.")
        return False
    
    # Resample to each timeframe
    logger.info("\n" + "=" * 70)
    logger.info("🔄 RESAMPLING PROCESS")
    logger.info("=" * 70)
    
    results = {}
    success_count = 0
    
    for tf_name, tf_freq in TIMEFRAMES.items():
        df_resampled = resample_timeframe(df_m1, tf_name, tf_freq)
        if df_resampled is not None:
            results[tf_name] = df_resampled
            if save_to_csv(df_resampled, tf_name):
                success_count += 1
    
    # Final summary
    logger.info("\n" + "=" * 70)
    if success_count == len(TIMEFRAMES):
        logger.info("✅✅✅ RESAMPLING COMPLETED SUCCESSFULLY! ✅✅✅")
    else:
        logger.warning(f"⚠️ Resampling completed with {success_count}/{len(TIMEFRAMES)} successful")
    logger.info("=" * 70)
    
    logger.info("\n📁 Files created in 'data' folder:")
    for tf_name in TIMEFRAMES.keys():
        file_path = os.path.join(DATA_DIR, f"XAUUSD_{tf_name}.csv")
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024
            logger.info(f"   ✅ XAUUSD_{tf_name}.csv ({size:.1f} KB)")
        else:
            logger.info(f"   ❌ XAUUSD_{tf_name}.csv (missing)")
    
    logger.info("\n🚀 Next steps:")
    logger.info("   1. python scripts\\fetch_all_data.py")
    logger.info("   2. python scripts\\generate_economic_calendar.py")
    logger.info("   3. python train.py --algo ppo --timesteps 10000 --strategy standard")
    
    return success_count == len(TIMEFRAMES)

if __name__ == "__main__":
    success = main()
    if not success:
        logger.error("\n❌ Resampling failed. Please check the errors above.")
        exit(1)