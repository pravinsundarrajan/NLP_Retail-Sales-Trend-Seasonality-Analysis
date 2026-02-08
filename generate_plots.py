import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")

# Load data
df = pd.read_csv('retail_sales.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df['Sales'] = df['Sales'].ffill()

print("Generating visualizations...")

# Plot 1: Raw Time Series
plt.figure(figsize=(15, 6))
plt.plot(df.index, df['Sales'], linewidth=1.5, color='steelblue')
plt.title('Retail Sales Time Series - Raw Data', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('01_raw_time_series.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created: 01_raw_time_series.png")

# Plot 2: Decomposition
decomposition = seasonal_decompose(df['Sales'], model='additive', period=7)
fig, axes = plt.subplots(4, 1, figsize=(15, 12))

axes[0].plot(df.index, df['Sales'], color='steelblue', linewidth=1.5)
axes[0].set_ylabel('Original', fontsize=11, fontweight='bold')
axes[0].set_title('Time Series Decomposition (Additive Model)', fontsize=16, fontweight='bold')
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
print("✓ Created: 02_decomposition.png")

# Plot 3: ACF and PACF
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

plot_acf(df['Sales'].dropna(), lags=40, ax=axes[0], color='steelblue')
axes[0].set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

plot_pacf(df['Sales'].dropna(), lags=40, ax=axes[1], color='coral')
axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_autocorrelation.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created: 03_autocorrelation.png")

# Stationarity Test
result = adfuller(df['Sales'].dropna())
print("\n" + "="*60)
print("STATIONARITY TEST (Augmented Dickey-Fuller)")
print("="*60)
print(f"Test Statistic: {result[0]:.6f}")
print(f"P-value: {result[1]:.6f}")
print(f"Lags Used: {result[2]}")
print("\nCritical Values:")
for key, value in result[4].items():
    print(f"  {key}: {value:.6f}")

if result[1] <= 0.05:
    print("\n✓ Series is STATIONARY (p-value ≤ 0.05)")
else:
    print("\n✗ Series is NON-STATIONARY (p-value > 0.05)")

print("\n" + "="*60)
print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("="*60)
