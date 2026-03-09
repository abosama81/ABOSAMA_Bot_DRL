"""
Economic Calendar Generator for ABOSAMA Bot DRL
Generates synthetic economic events from 2015 to current year
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import random

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "economic_calendar.csv")

# Economic events database
EVENTS = {
    'HIGH': [
        ('Non-Farm Payrolls', 'NFP', 'First Friday of every month at 13:30'),
        ('CPI', 'CPI', 'Monthly, usually 12th-15th at 13:30'),
        ('Core CPI', 'Core CPI', 'Same day as CPI at 13:30'),
        ('FOMC Rate Decision', 'FOMC', '8 times per year, Wed at 19:00'),
        ('Fed Chair Press Conference', 'FOMC Press', 'After FOMC at 19:30'),
        ('GDP', 'GDP', 'Quarterly, Advanced, Preliminary, Final'),
        ('PCE', 'PCE', 'Monthly, usually 4th week at 13:30'),
        ('Unemployment Rate', 'Unemployment', 'Same day as NFP at 13:30'),
        ('Initial Jobless Claims', 'Jobless Claims', 'Every Thursday at 13:30'),
        ('ISM Manufacturing PMI', 'ISM Manufacturing', 'First business day of month at 15:00'),
        ('ISM Services PMI', 'ISM Services', 'Third business day of month at 15:00'),
        ('Retail Sales', 'Retail Sales', 'Monthly, mid-month at 13:30'),
        ('PPI', 'PPI', 'Monthly, 2nd week at 13:30'),
        ('Core PPI', 'Core PPI', 'Same day as PPI at 13:30'),
        ('Michigan Consumer Sentiment', 'Michigan', 'Bi-monthly, Fri at 15:00'),
        ('Building Permits', 'Housing', 'Monthly, mid-month at 13:30'),
        ('Housing Starts', 'Housing', 'Same day as permits at 13:30'),
        ('Existing Home Sales', 'Existing Homes', 'Monthly, 3rd week at 15:00'),
        ('New Home Sales', 'New Homes', 'Monthly, last week at 15:00'),
        ('Durable Goods Orders', 'Durable Goods', 'Monthly, 4th week at 13:30'),
        ('Factory Orders', 'Factory Orders', 'Monthly, 1st week at 15:00'),
        ('Trade Balance', 'Trade Balance', 'Monthly, 1st week at 13:30'),
        ('Treasury Budget', 'Treasury', 'Monthly, 2nd week at 19:00'),
        ('Philadelphia Fed Index', 'Philly Fed', 'Monthly, 3rd week at 13:30'),
        ('Empire State Index', 'Empire State', 'Monthly, 2nd week at 13:30'),
        ('JOLTS Job Openings', 'JOLTS', 'Monthly, 1st week at 15:00'),
        ('Consumer Confidence', 'Consumer Confidence', 'Monthly, last Tue at 15:00'),
    ],
    'MEDIUM': [
        ('CB Leading Index', 'Leading Index', 'Monthly'),
        ('Chicago PMI', 'Chicago PMI', 'Monthly, last business day'),
        ('Dallas Fed Index', 'Dallas Fed', 'Monthly, 4th week'),
        ('Richmond Fed Index', 'Richmond Fed', 'Monthly, 3rd week'),
        ('Kansas City Fed Index', 'KC Fed', 'Monthly, 4th week'),
        ('MBA Mortgage Applications', 'Mortgage Apps', 'Weekly, Wed at 12:00'),
        ('EIA Crude Oil Inventory', 'EIA', 'Weekly, Wed at 15:30'),
        ('EIA Natural Gas Storage', 'EIA Gas', 'Weekly, Thu at 15:30'),
        ('API Crude Oil Inventory', 'API', 'Weekly, Tue at 21:30'),
        ('Fed Balance Sheet', 'Fed Balance Sheet', 'Weekly, Thu at 21:30'),
        ('Money Supply', 'Money Supply', 'Weekly, Thu at 21:30'),
        ('4-Week Bill Auction', 'Bill Auction', 'Weekly'),
        ('3-Year Note Auction', 'Note Auction', 'Monthly'),
        ('10-Year Note Auction', 'Note Auction', 'Monthly'),
        ('30-Year Bond Auction', 'Bond Auction', 'Monthly'),
        ('Consumer Credit', 'Consumer Credit', 'Monthly, 1st week'),
        ('Wholesale Inventories', 'Wholesale', 'Monthly, 2nd week'),
        ('Business Inventories', 'Business', 'Monthly, 3rd week'),
        ('Industrial Production', 'Industrial', 'Monthly, 3rd week'),
        ('Capacity Utilization', 'Capacity', 'Same as Industrial Production'),
        ('Philadelphia Fed Business Outlook', 'Philly Fed', 'Monthly, 3rd week'),
        ('NY Empire State Manufacturing', 'Empire State', 'Monthly, 2nd week'),
        ('Import Prices', 'Import Prices', 'Monthly, 3rd week'),
        ('Export Prices', 'Export Prices', 'Same as Import Prices'),
    ],
    'LOW': [
        ('Redbook Index', 'Redbook', 'Weekly, Tue'),
        ('Johnson Redbook', 'Redbook', 'Weekly, Tue'),
        ('ICSC Chain Store Sales', 'ICSC', 'Weekly, Tue'),
        ('MBA Purchase Index', 'MBA', 'Weekly, Wed'),
        ('Mortgage Refinance Index', 'MBA', 'Weekly, Wed'),
        ('EIA Refinery Utilization', 'EIA', 'Weekly, Wed'),
        ('EIA Gasoline Production', 'EIA', 'Weekly, Wed'),
        ('EIA Distillate Production', 'EIA', 'Weekly, Wed'),
        ('Baker Hughes Oil Rig Count', 'Baker Hughes', 'Weekly, Fri at 18:00'),
        ('Baker Hughes Gas Rig Count', 'Baker Hughes', 'Weekly, Fri at 18:00'),
        ('Baker Hughes Total Rig Count', 'Baker Hughes', 'Weekly, Fri at 18:00'),
        ('CFTC Gold Speculative Positions', 'CFTC', 'Weekly, Fri at 20:30'),
        ('CFTC Silver Speculative Positions', 'CFTC', 'Weekly, Fri at 20:30'),
        ('CFTC Dollar Index Positions', 'CFTC', 'Weekly, Fri at 20:30'),
        ('Fed Daly Speech', 'Fed Speech', 'Occasional'),
        ('Fed Williams Speech', 'Fed Speech', 'Occasional'),
        ('Fed Bostic Speech', 'Fed Speech', 'Occasional'),
        ('Fed Bowman Speech', 'Fed Speech', 'Occasional'),
        ('Fed Waller Speech', 'Fed Speech', 'Occasional'),
        ('Fed Cook Speech', 'Fed Speech', 'Occasional'),
        ('Fed Jefferson Speech', 'Fed Speech', 'Occasional'),
        ('Fed Kugler Speech', 'Fed Speech', 'Occasional'),
    ]
}

def get_nth_weekday(year, month, weekday, n, hour=13, minute=30):
    """Get nth weekday of month (e.g., first Friday)"""
    # First day of month
    first_day = datetime(year, month, 1)
    
    # Find first occurrence of target weekday
    days_ahead = weekday - first_day.weekday()
    if days_ahead < 0:
        days_ahead += 7
    
    # Add (n-1) weeks
    target_day = first_day + timedelta(days=days_ahead + (n-1)*7)
    
    # Check if still in same month
    if target_day.month != month:
        # If not, take last occurrence of previous week
        target_day = first_day + timedelta(days=days_ahead + (n-2)*7)
    
    return target_day.replace(hour=hour, minute=minute)

def get_last_weekday(year, month, weekday, hour=13, minute=30):
    """Get last occurrence of weekday in month"""
    # Go to first day of next month, then back
    if month == 12:
        next_month = datetime(year+1, 1, 1)
    else:
        next_month = datetime(year, month+1, 1)
    
    # Go back one day at a time until we hit target weekday
    current = next_month - timedelta(days=1)
    while current.weekday() != weekday:
        current -= timedelta(days=1)
    
    return current.replace(hour=hour, minute=minute)

def generate_events_for_year(year):
    """Generate all economic events for a specific year"""
    events = []
    
    # NFP (First Friday)
    nfp_date = get_nth_weekday(year, 1, 4, 1, 13, 30)  # Friday = 4
    for month in range(1, 13):
        try:
            date = get_nth_weekday(year, month, 4, 1, 13, 30)
            events.append({
                'datetime': date,
                'event': 'Non-Farm Payrolls',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': 'NFP - Monthly jobs report'
            })
            events.append({
                'datetime': date,
                'event': 'Unemployment Rate',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': 'Unemployment Rate'
            })
        except:
            continue
    
    # CPI (Mid-month, usually 12th-15th)
    cpi_dates = [12, 13, 14, 15]
    for month in range(1, 13):
        cpi_day = random.choice(cpi_dates)
        try:
            date = datetime(year, month, cpi_day, 13, 30)
            events.append({
                'datetime': date,
                'event': 'CPI',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': 'Consumer Price Index'
            })
            events.append({
                'datetime': date,
                'event': 'Core CPI',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': 'Core CPI (ex-food & energy)'
            })
        except:
            # If day invalid (e.g., Feb 30), use last day of month
            if month == 12:
                date = datetime(year, month, 31, 13, 30)
            else:
                date = datetime(year, month+1, 1, 13, 30) - timedelta(days=1)
            events.append({
                'datetime': date,
                'event': 'CPI',
                'impact': 'HIGH',
                'currency': 'USD'
            })
            events.append({
                'datetime': date,
                'event': 'Core CPI',
                'impact': 'HIGH',
                'currency': 'USD'
            })
    
    # FOMC (8 meetings per year)
    fomc_months = [1, 3, 5, 6, 7, 9, 11, 12]
    for month in fomc_months:
        # Usually 3rd week, Wednesday
        fomc_date = get_nth_weekday(year, month, 2, 3, 19, 0)  # Wednesday = 2
        events.append({
            'datetime': fomc_date,
            'event': 'FOMC Rate Decision',
            'impact': 'HIGH',
            'currency': 'USD',
            'description': 'Federal Reserve interest rate decision'
        })
        events.append({
            'datetime': fomc_date.replace(hour=19, minute=30),
            'event': 'Fed Chair Press Conference',
            'impact': 'HIGH',
            'currency': 'USD',
            'description': 'Jerome Powell press conference'
        })
    
    # GDP (Quarterly - Advanced, Preliminary, Final)
    gdp_months = [1, 4, 7, 10]  # Advanced (1st release)
    for month in gdp_months:
        # Usually last week of month
        gdp_date = get_last_weekday(year, month, 4, 13, 30)  # Friday
        events.append({
            'datetime': gdp_date,
            'event': 'GDP',
            'impact': 'HIGH',
            'currency': 'USD',
            'description': f'GDP Advanced (Q{((month-1)//3)+1})'
        })
        
        # Preliminary (next month)
        if month + 1 <= 12:
            prelim_date = get_last_weekday(year, month+1, 4, 13, 30)
            events.append({
                'datetime': prelim_date,
                'event': 'GDP',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': f'GDP Preliminary (Q{((month-1)//3)+1})'
            })
        
        # Final (next next month)
        if month + 2 <= 12:
            final_date = get_last_weekday(year, month+2, 4, 13, 30)
            events.append({
                'datetime': final_date,
                'event': 'GDP',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': f'GDP Final (Q{((month-1)//3)+1})'
            })
    
    # PCE (Monthly, last week)
    for month in range(1, 13):
        pce_date = get_last_weekday(year, month, 4, 13, 30)  # Friday
        events.append({
            'datetime': pce_date,
            'event': 'PCE',
            'impact': 'HIGH',
            'currency': 'USD',
            'description': 'Personal Consumption Expenditures'
        })
    
    # Jobless Claims (Every Thursday)
    for month in range(1, 13):
        # First Thursday of month
        first_thu = get_nth_weekday(year, month, 3, 1, 13, 30)  # Thursday = 3
        # Generate all Thursdays in month
        current = first_thu
        while current.month == month:
            events.append({
                'datetime': current,
                'event': 'Initial Jobless Claims',
                'impact': 'HIGH',
                'currency': 'USD',
                'description': 'Weekly jobless claims'
            })
            current += timedelta(days=7)
    
    # ISM Manufacturing (1st business day)
    for month in range(1, 13):
        ism_date = get_nth_weekday(year, month, 0, 1, 15, 0)  # Monday
        events.append({
            'datetime': ism_date,
            'event': 'ISM Manufacturing PMI',
            'impact': 'HIGH',
            'currency': 'USD'
        })
    
    # ISM Services (3rd business day)
    for month in range(1, 13):
        ism_date = get_nth_weekday(year, month, 2, 1, 15, 0)  # Wednesday
        events.append({
            'datetime': ism_date,
            'event': 'ISM Services PMI',
            'impact': 'HIGH',
            'currency': 'USD'
        })
    
    # Retail Sales (Mid-month)
    for month in range(1, 13):
        retail_date = datetime(year, month, random.randint(12, 16), 13, 30)
        events.append({
            'datetime': retail_date,
            'event': 'Retail Sales',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
    
    # PPI (2nd week)
    for month in range(1, 13):
        ppi_date = datetime(year, month, random.randint(8, 14), 13, 30)
        events.append({
            'datetime': ppi_date,
            'event': 'PPI',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
        events.append({
            'datetime': ppi_date,
            'event': 'Core PPI',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
    
    # Michigan Consumer Sentiment (Bi-monthly, Friday)
    for month in range(1, 13, 2):
        mich_date = get_nth_weekday(year, month, 4, 2, 15, 0)  # 2nd Friday
        events.append({
            'datetime': mich_date,
            'event': 'Michigan Consumer Sentiment',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
        # Preliminary
        mich_prelim = get_nth_weekday(year, month, 4, 1, 15, 0)  # 1st Friday
        events.append({
            'datetime': mich_prelim,
            'event': 'Michigan Consumer Sentiment (Prelim)',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
    
    # Housing data (mid-month)
    for month in range(1, 13):
        housing_date = datetime(year, month, random.randint(16, 22), 13, 30)
        events.append({
            'datetime': housing_date,
            'event': 'Building Permits',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
        events.append({
            'datetime': housing_date,
            'event': 'Housing Starts',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
    
    # Existing Home Sales (3rd week)
    for month in range(1, 13):
        existing_date = datetime(year, month, random.randint(20, 26), 15, 0)
        events.append({
            'datetime': existing_date,
            'event': 'Existing Home Sales',
            'impact': 'MEDIUM',
            'currency': 'USD'
        })
    
    # Add some random MEDIUM and LOW events
    medium_events = list(EVENTS['MEDIUM'])
    low_events = list(EVENTS['LOW'])
    
    for month in range(1, 13):
        # 5-8 MEDIUM events per month
        num_medium = random.randint(5, 8)
        selected_medium = random.sample(medium_events, min(num_medium, len(medium_events)))
        
        for event_name, _, _ in selected_medium:
            event_date = datetime(year, month, random.randint(5, 25), 
                                 random.choice([8, 13, 15, 19, 21]), 
                                 random.choice([0, 30]))
            events.append({
                'datetime': event_date,
                'event': event_name,
                'impact': 'MEDIUM',
                'currency': 'USD'
            })
        
        # 10-15 LOW events per month
        num_low = random.randint(10, 15)
        selected_low = random.sample(low_events, min(num_low, len(low_events)))
        
        for event_name, _, _ in selected_low:
            event_date = datetime(year, month, random.randint(1, 28),
                                 random.choice([8, 13, 15, 19, 21]),
                                 random.choice([0, 30]))
            events.append({
                'datetime': event_date,
                'event': event_name,
                'impact': 'LOW',
                'currency': 'USD'
            })
    
    return events

def main():
    """Main function to generate economic calendar from 2015 to current year"""
    logger.info("=" * 70)
    logger.info("📅 ECONOMIC CALENDAR GENERATOR")
    logger.info("=" * 70)
    
    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Generate from 2015 to current year
    current_year = datetime.now().year
    start_year = 2015
    
    logger.info(f"📊 Generating events from {start_year} to {current_year}")
    
    all_events = []
    
    for year in range(start_year, current_year + 1):
        logger.info(f"   Processing {year}...")
        year_events = generate_events_for_year(year)
        all_events.extend(year_events)
        logger.info(f"      ✅ {len(year_events)} events for {year}")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_events)
    
    # Sort by datetime
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False)
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("📊 GENERATION SUMMARY")
    logger.info("=" * 70)
    logger.info(f"✅ Total events: {len(df):,}")
    logger.info(f"📅 Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    logger.info(f"📁 Saved to: {OUTPUT_FILE}")
    
    # Impact breakdown
    impact_counts = df['impact'].value_counts()
    logger.info("\n📊 Impact breakdown:")
    for impact, count in impact_counts.items():
        logger.info(f"   {impact}: {count} events")
    
    # Show sample
    logger.info("\n📋 Sample events (first 10):")
    for i, row in df.head(10).iterrows():
        logger.info(f"   {row['datetime']} | {row['event']:35s} | {row['impact']} impact")
    
    logger.info("\n" + "=" * 70)
    logger.info("✅✅✅ ECONOMIC CALENDAR GENERATION COMPLETED!")
    logger.info("=" * 70)
    
    return df

if __name__ == "__main__":
    try:
        df = main()
        logger.info(f"\n🚀 Next: python scripts/fetch_all_data.py")
    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()