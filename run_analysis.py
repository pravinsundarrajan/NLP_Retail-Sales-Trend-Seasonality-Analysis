"""
Simplified runner for retail sales analysis with guaranteed plot generation
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

print("\n" + "="*70)
print("RETAIL SALES ANALYSIS - STARTING")
print("="*70)

# Load data
print("\n[1/5] Loading data...")
df = pd.read_csv('retail_sales.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df['Sales'] = df['Sales'].ffill()
print(f"✓ Loaded {len(df)} records from {df.index.min().date()} to {df.index.max().date()}")

# Plot 1: Raw Time Series
print("\n[2/5] Generating raw time series plot...")
plt.figure(figsize=(15, 6))
plt.plot(df.index, df['Sales'], linewidth=1.5, color='steelblue', alpha=0.8)
plt.title('Retail Sales Time Series - Raw Data', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('01_raw_time_series.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 01_raw_time_series.png")

# Plot 2: Decomposition
print("\n[3/5] Performing time series decomposition...")
decomposition = seasonal_decompose(df['Sales'], model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(15, 12))

axes[0].plot(df.index, df['Sales'], color='steelblue', linewidth=1.5)
axes[0].set_ylabel('Original', fontsize=11, fontweight='bold')
axes[0].set_title('Time Series Decomposition (Additive Model)', fontsize=16, fontweight='bold', pad=20)
axes[0].grid(True, alpha=0.3)

axes[1].plot(decomposition.trend.index, decomposition.trend, color='orange', linewidth=2)
axes[1].set_ylabel('Trend', fontsize=11, fontweight='bold')
axes[1].grid(True, alpha=0.3)

axes[2].plot(decomposition.seasonal.index, decomposition.seasonal, color='green', linewidth=1.5)
axes[2].set_ylabel('Seasonality', fontsize=11, fontweight='bold')
axes[2].grid(True, alpha=0.3)

axes[3].plot(decomposition.resid.index, decomposition.resid, color='red', linewidth=1, alpha=0.7)
axes[3].set_ylabel('Residual', fontsize=11, fontweight='bold')
axes[3].set_xlabel('Date', fontsize=11)
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('02_decomposition.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 02_decomposition.png")

# Plot 3: ACF and PACF
print("\n[4/5] Generating autocorrelation plots...")
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

plot_acf(df['Sales'].dropna(), lags=40, ax=axes[0], color='steelblue')
axes[0].set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold', pad=15)
axes[0].set_xlabel('Lag', fontsize=11)
axes[0].set_ylabel('Correlation', fontsize=11)
axes[0].grid(True, alpha=0.3)

plot_pacf(df['Sales'].dropna(), lags=40, ax=axes[1], color='coral')
axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=14, fontweight='bold', pad=15)
axes[1].set_xlabel('Lag', fontsize=11)
axes[1].set_ylabel('Correlation', fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_autocorrelation.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 03_autocorrelation.png")

# Stationarity Test
print("\n[5/5] Performing stationarity test...")
result = adfuller(df['Sales'].dropna())

print("\n" + "="*70)
print("AUGMENTED DICKEY-FULLER TEST RESULTS")
print("="*70)
print(f"Test Statistic:        {result[0]:.6f}")
print(f"P-value:               {result[1]:.6f}")
print(f"Number of Lags Used:   {result[2]}")
print(f"Number of Observations: {result[3]}")
print("\nCritical Values:")
for key, value in result[4].items():
    print(f"  {key:>5}: {value:.6f}")

print("\n" + "-"*70)
if result[1] <= 0.05:
    print("✓ CONCLUSION: The series is STATIONARY")
    print("  (p-value ≤ 0.05, reject null hypothesis)")
else:
    print("✗ CONCLUSION: The series is NON-STATIONARY")
    print("  (p-value > 0.05, fail to reject null hypothesis)")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print("\n📊 Generated Visualizations:")
print("  1. 01_raw_time_series.png")
print("  2. 02_decomposition.png")
print("  3. 03_autocorrelation.png")
print("\n✓ All files saved in current directory\n")
