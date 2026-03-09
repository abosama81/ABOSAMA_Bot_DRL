"""
MT5 Auto Data Downloader untuk ABOSAMA Bot DRL
Download XAUUSD M1 dari Jan 2025 - Dec 2026
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime
import time
import os

print("=" * 60)
print("📥 MT5 AUTO DATA DOWNLOADER")
print("=" * 60)

# Step 1: Initialize MT5
print("\n1️⃣  Menyambung ke MetaTrader 5...")
if not mt5.initialize():
    print("❌ Gagal initialize MT5")
    print(f"   Error code: {mt5.last_error()}")
    quit()
print("✅ Berjaya sambung ke MT5")

# Step 2: Check if XAUUSD available
print("\n2️⃣  Mengesah XAUUSD...")
symbols = mt5.symbols_get()
xauusd_found = False
for s in symbols:
    if s.name == "XAUUSD":
        xauusd_found = True
        break

if not xauusd_found:
    print("❌ XAUUSD takde dalam senarai symbol")
    print("   Sila check MT5 - View → Symbols")
    mt5.shutdown()
    quit()
print("✅ XAUUSD dijumpai")

# Step 3: Set parameters
print("\n3️⃣  Setting parameter download...")
symbol = "XAUUSD"
timeframe = mt5.TIMEFRAME_M1  # M1 data

# Set date range
start_date = datetime(2025, 1, 1)
end_date = datetime(2026, 12, 31)

print(f"   Symbol: {symbol}")
print(f"   Timeframe: M1")
print(f"   From: {start_date}")
print(f"   To: {end_date}")

# Step 4: Download data
print("\n4️⃣  Downloading data...")
print("   🟡 Ini akan ambil masa 2-5 minit...")
print("   🟡 Jangan tutup MT5 semasa proses...")

try:
    rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
    
    if rates is None or len(rates) == 0:
        print("❌ Data gagal di-download")
        print(f"   Error: {mt5.last_error()}")
        mt5.shutdown()
        quit()
    
    print(f"✅ Berjaya download {len(rates):,} bars M1")
    
except Exception as e:
    print(f"❌ Error masa download: {e}")
    mt5.shutdown()
    quit()

# Step 5: Convert to DataFrame
print("\n5️⃣  Memproses data...")
df = pd.DataFrame(rates)
df['time'] = pd.to_datetime(df['time'], unit='s')

# Show sample
print(f"\n📊 Sample data (first 5 rows):")
print(df[['time', 'open', 'high', 'low', 'close', 'tick_volume']].head())

# Step 6: Save to CSV
print("\n6️⃣  Menyimpan ke CSV...")

# Create data folder if not exists
os.makedirs("data", exist_ok=True)

output_file = "data/XAUUSD_M1_2025_2026.csv"
df.to_csv(output_file, index=False)

print(f"✅ Data disimpan ke: {output_file}")

# Step 7: Summary
print("\n" + "=" * 60)
print("📊 DOWNLOAD SUMMARY")
print("=" * 60)
print(f"✅ Total bars: {len(df):,}")
print(f"✅ Date range: {df['time'].min()} to {df['time'].max()}")
print(f"✅ File size: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")
print(f"✅ Location: {output_file}")
print("\n" + "=" * 60)
print("✅✅✅ DOWNLOAD COMPLETED!")
print("=" * 60)

# Step 8: Next steps
print("\n🚀 NEXT STEPS:")
print("1. python scripts\\resample_m1_to_all_timeframes.py")
print("2. python train_real.py --algo ppo --timesteps 500000 --strategy aggressive")

# Disconnect
mt5.shutdown()