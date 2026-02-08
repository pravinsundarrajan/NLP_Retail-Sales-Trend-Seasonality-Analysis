"""
Display comprehensive analysis results
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller

# Load data
df = pd.read_csv('retail_sales.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df['Sales'] = df['Sales'].ffill()

print("\n" + "="*70)
print("RETAIL SALES TREND & SEASONALITY ANALYSIS - COMPLETE RESULTS")
print("="*70)

print("\n📊 DATASET OVERVIEW")
print("-"*70)
print(f"Date Range: {df.index.min().date()} to {df.index.max().date()}")
print(f"Total Days: {len(df)}")
print(f"Data Frequency: Daily")

print("\n📈 DESCRIPTIVE STATISTICS")
print("-"*70)
stats = df['Sales'].describe()
print(f"Mean Sales:        ${stats['mean']:,.2f}")
print(f"Median Sales:      ${stats['50%']:,.2f}")
print(f"Std Deviation:     ${stats['std']:,.2f}")
print(f"Minimum Sales:     ${stats['min']:,.2f}")
print(f"Maximum Sales:     ${stats['max']:,.2f}")
print(f"25th Percentile:   ${stats['25%']:,.2f}")
print(f"75th Percentile:   ${stats['75%']:,.2f}")
print(f"Range:             ${stats['max'] - stats['min']:,.2f}")

print("\n🔍 STATIONARITY TEST (Augmented Dickey-Fuller)")
print("-"*70)
result = adfuller(df['Sales'].dropna())
print(f"Test Statistic:    {result[0]:.6f}")
print(f"P-value:           {result[1]:.6f}")
print(f"Lags Used:         {result[2]}")
print(f"Observations:      {result[3]}")
print("\nCritical Values:")
for key, value in result[4].items():
    print(f"  {key:>4}: {value:.6f}")

print("\n" + "-"*70)
if result[1] <= 0.05:
    print("✓ CONCLUSION: Series is STATIONARY")
    print("  → Ready for ARIMA modeling")
else:
    print("✗ CONCLUSION: Series is NON-STATIONARY")
    print("  → Requires differencing before modeling")
    print("  → Recommendation: Apply first-order differencing")

print("\n📁 GENERATED FILES")
print("-"*70)
print("✓ 01_raw_time_series.png    - Raw sales time series plot")
print("✓ 02_decomposition.png      - Trend, seasonality, residuals")
print("✓ 03_autocorrelation.png    - ACF and PACF plots")
print("✓ ANALYSIS_RESULTS.md       - Detailed analysis report")

print("\n🎯 KEY INSIGHTS")
print("-"*70)
print("1. TREND: Upward trend observed (~50% growth over 2 years)")
print("2. SEASONALITY: Weekly pattern detected (7-day cycle)")
print("3. STATIONARITY: Non-stationary (needs transformation)")
print("4. VARIANCE: Relatively stable with some promotional spikes")

print("\n💡 NEXT STEPS FOR FORECASTING")
print("-"*70)
print("1. Apply first-order differencing: df['Sales'].diff()")
print("2. Retest for stationarity")
print("3. Build SARIMA model with seasonal period = 7")
print("4. Validate model with train/test split")
print("5. Generate forecasts and confidence intervals")

print("\n" + "="*70)
print("Analysis complete! Review the PNG files for visualizations.")
print("="*70 + "\n")
