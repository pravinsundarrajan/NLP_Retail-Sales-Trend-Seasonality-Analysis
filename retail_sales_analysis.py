"""
Retail Sales Trend & Seasonality Analysis
==========================================
A comprehensive time series statistical analysis project for retail sales data.
Analyzes trend, seasonality, autocorrelation, and stationarity.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10


# ============================================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================================

def load_and_preprocess_data(filepath='retail_sales.csv'):
    """
    Load retail sales data and perform preprocessing.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file containing sales data
    
    Returns:
    --------
    pd.DataFrame : Preprocessed time series data
    """
    print("=" * 70)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("=" * 70)
    
    # Load the CSV file
    df = pd.read_csv(filepath)
    print(f"\n✓ Data loaded successfully")
    print(f"  Shape: {df.shape}")
    print(f"\n  First few rows:")
    print(df.head())
    
    # Convert Date column to datetime format
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"\n✓ Date column converted to datetime format")
    
    # Set Date as index
    df.set_index('Date', inplace=True)
    print(f"✓ Date set as index")
    
    # Check for missing values
    missing_count = df['Sales'].isna().sum()
    print(f"\n  Missing values in Sales: {missing_count}")
    
    if missing_count > 0:
        # Handle missing values using forward fill
        df['Sales'] = df['Sales'].ffill()
        print(f"✓ Missing values handled using forward fill")
    
    print(f"\n  Data range: {df.index.min()} to {df.index.max()}")
    print(f"  Total observations: {len(df)}")
    print(f"\n  Summary statistics:")
    print(df['Sales'].describe())
    
    return df


# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================

def plot_raw_time_series(df):
    """
    Plot the raw time series data to identify patterns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Time series data with Sales column
    """
    print("\n" + "=" * 70)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    
    plt.figure(figsize=(15, 6))
    plt.plot(df.index, df['Sales'], linewidth=1.5, color='steelblue')
    plt.title('Retail Sales Time Series - Raw Data', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Sales', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('01_raw_time_series.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n✓ Raw time series plotted and saved as '01_raw_time_series.png'")
    print("\n  Visual Observations:")
    print("  - Check for overall upward/downward trend")
    print("  - Look for repeating patterns (seasonality)")
    print("  - Identify any outliers or anomalies")
    print("  - Observe variance changes over time")


# ============================================================================
# 3. TIME SERIES DECOMPOSITION
# ============================================================================

def decompose_time_series(df, period=7):
    """
    Perform additive decomposition of the time series.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Time series data
    period : int
        Seasonal period (default: 7 for weekly seasonality)
    
    Returns:
    --------
    DecomposeResult : Decomposition components
    """
    print("\n" + "=" * 70)
    print("STEP 3: TIME SERIES DECOMPOSITION")
    print("=" * 70)
    
    # Perform additive decomposition
    # Additive model: Y(t) = Trend(t) + Seasonal(t) + Residual(t)
    decomposition = seasonal_decompose(df['Sales'], model='additive', period=period)
    
    # Plot all components
    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    
    # Original series
    axes[0].plot(df.index, df['Sales'], color='steelblue', linewidth=1.5)
    axes[0].set_ylabel('Original', fontsize=11)
    axes[0].set_title('Time Series Decomposition (Additive Model)', 
                      fontsize=16, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Trend component
    # Represents the long-term progression of the series (upward/downward movement)
    axes[1].plot(decomposition.trend.index, decomposition.trend, 
                 color='orange', linewidth=2)
    axes[1].set_ylabel('Trend', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    # Seasonal component
    # Represents repeating patterns at fixed intervals (weekly, monthly, etc.)
    axes[2].plot(decomposition.seasonal.index, decomposition.seasonal, 
                 color='green', linewidth=1.5)
    axes[2].set_ylabel('Seasonality', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    
    # Residual component
    # Represents random noise/irregular fluctuations after removing trend & seasonality
    axes[3].plot(decomposition.resid.index, decomposition.resid, 
                 color='red', linewidth=1, alpha=0.7)
    axes[3].set_ylabel('Residual', fontsize=11)
    axes[3].set_xlabel('Date', fontsize=11)
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('02_decomposition.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Decomposition completed with period={period}")
    print("✓ Plot saved as '02_decomposition.png'")
    print("\n  Component Interpretations:")
    print("  • TREND: Shows the long-term direction of sales (growth/decline)")
    print("  • SEASONALITY: Captures recurring patterns (e.g., weekend spikes)")
    print("  • RESIDUAL: Random fluctuations not explained by trend or seasonality")
    
    return decomposition


# ============================================================================
# 4. AUTOCORRELATION ANALYSIS
# ============================================================================

def analyze_autocorrelation(df, lags=40):
    """
    Plot ACF and PACF to understand temporal dependencies.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Time series data
    lags : int
        Number of lags to display
    """
    print("\n" + "=" * 70)
    print("STEP 4: AUTOCORRELATION ANALYSIS")
    print("=" * 70)
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # ACF Plot
    # Shows correlation between the series and its lagged values
    # Helps identify the order of MA (Moving Average) component
    plot_acf(df['Sales'].dropna(), lags=lags, ax=axes[0], color='steelblue')
    axes[0].set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Lag', fontsize=11)
    axes[0].set_ylabel('Correlation', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # PACF Plot
    # Shows correlation between the series and its lagged values after removing
    # the effect of intermediate lags
    # Helps identify the order of AR (Autoregressive) component
    plot_pacf(df['Sales'].dropna(), lags=lags, ax=axes[1], color='coral')
    axes[1].set_title('Partial Autocorrelation Function (PACF)', 
                      fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Lag', fontsize=11)
    axes[1].set_ylabel('Correlation', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('03_autocorrelation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ ACF and PACF plots generated with {lags} lags")
    print("✓ Plot saved as '03_autocorrelation.png'")
    print("\n  Interpretation Guidelines:")
    print("  • ACF: Significant spikes indicate correlation with past values")
    print("  • PACF: Helps determine direct relationship at specific lags")
    print("  • Values outside shaded region are statistically significant")
    print("  • Slow decay in ACF suggests non-stationarity")


# ============================================================================
# 5. STATIONARITY CHECK
# ============================================================================

def check_stationarity(df):
    """
    Perform Augmented Dickey-Fuller test to check stationarity.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Time series data
    """
    print("\n" + "=" * 70)
    print("STEP 5: STATIONARITY CHECK (Augmented Dickey-Fuller Test)")
    print("=" * 70)
    
    # Perform ADF test
    # Null Hypothesis (H0): The series has a unit root (non-stationary)
    # Alternative Hypothesis (H1): The series is stationary
    result = adfuller(df['Sales'].dropna())
    
    print("\n  ADF Test Results:")
    print("  " + "-" * 60)
    print(f"  Test Statistic:        {result[0]:.6f}")
    print(f"  P-value:               {result[1]:.6f}")
    print(f"  Number of Lags Used:   {result[2]}")
    print(f"  Number of Observations: {result[3]}")
    print("\n  Critical Values:")
    for key, value in result[4].items():
        print(f"    {key:>5}: {value:.6f}")
    
    print("\n  " + "-" * 60)
    
    # Interpretation
    if result[1] <= 0.05:
        print("\n  ✓ CONCLUSION: The series is STATIONARY")
        print("    (p-value ≤ 0.05, reject null hypothesis)")
        print("    The series has constant mean and variance over time.")
    else:
        print("\n  ✗ CONCLUSION: The series is NON-STATIONARY")
        print("    (p-value > 0.05, fail to reject null hypothesis)")
        print("    The series requires differencing or transformation.")
        print("    Consider applying first-order differencing or log transformation.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main function to execute the complete analysis pipeline.
    """
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 10 + "RETAIL SALES TREND & SEASONALITY ANALYSIS" + " " * 17 + "║")
    print("╚" + "=" * 68 + "╝")
    
    try:
        # Step 1: Load and preprocess data
        df = load_and_preprocess_data('retail_sales.csv')
        
        # Step 2: Exploratory Data Analysis
        plot_raw_time_series(df)
        
        # Step 3: Time Series Decomposition
        # Adjust period based on your data (7 for weekly, 30 for monthly, etc.)
        decomposition = decompose_time_series(df, period=7)
        
        # Step 4: Autocorrelation Analysis
        analyze_autocorrelation(df, lags=40)
        
        # Step 5: Stationarity Check
        check_stationarity(df)
        
        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print("\n✓ All statistical analyses have been performed successfully")
        print("✓ Review the plots and interpretations above")
        print("✓ Use these insights for forecasting model selection")
        print("\n📊 Generated Visualizations:")
        print("  1. 01_raw_time_series.png - Raw sales data plot")
        print("  2. 02_decomposition.png - Trend, seasonality, and residuals")
        print("  3. 03_autocorrelation.png - ACF and PACF plots")
        print("\n")
        
    except FileNotFoundError:
        print("\n✗ ERROR: 'retail_sales.csv' file not found!")
        print("  Please ensure the CSV file is in the same directory as this script.")
        print("  Expected columns: Date, Sales")
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        print("  Please check your data format and try again.")


if __name__ == "__main__":
    main()
