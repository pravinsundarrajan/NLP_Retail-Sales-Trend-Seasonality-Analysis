"""
Sample Data Generator for Retail Sales Analysis
Generates synthetic retail sales data with trend, seasonality, and noise
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Generate date range (2 years of daily data)
start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 12, 31)
dates = pd.date_range(start=start_date, end=end_date, freq='D')

# Number of observations
n = len(dates)

# Create trend component (gradual increase over time)
trend = np.linspace(1000, 1500, n)

# Create seasonal component (weekly pattern - higher sales on weekends)
seasonal = 200 * np.sin(2 * np.pi * np.arange(n) / 7) + 150 * np.sin(2 * np.pi * np.arange(n) / 365.25)

# Create random noise
noise = np.random.normal(0, 50, n)

# Combine components to create sales data
sales = trend + seasonal + noise

# Add some promotional spikes (random high sales days)
promotional_days = np.random.choice(n, size=20, replace=False)
sales[promotional_days] += np.random.uniform(300, 500, 20)

# Ensure no negative sales
sales = np.maximum(sales, 100)

# Create DataFrame
df = pd.DataFrame({
    'Date': dates,
    'Sales': sales.round(2)
})

# Introduce a few missing values randomly
missing_indices = np.random.choice(n, size=5, replace=False)
df.loc[missing_indices, 'Sales'] = np.nan

# Save to CSV
df.to_csv('retail_sales.csv', index=False)

print("✓ Sample data generated successfully!")
print(f"  File: retail_sales.csv")
print(f"  Records: {len(df)}")
print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"  Missing values: {df['Sales'].isna().sum()}")
print(f"\nFirst few rows:")
print(df.head(10))
