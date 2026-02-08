# Retail Sales Trend & Seasonality Analysis

A comprehensive time series statistical analysis project for analyzing retail sales data, identifying trends, seasonality patterns, and checking stationarity.

## Project Overview

This project analyzes daily retail sales data from a nationwide retail company to understand:
- Long-term trends
- Seasonal patterns (weekends, festivals, etc.)
- Random fluctuations
- Stationarity properties

## System Requirements

- Python 3.x
- pandas
- numpy
- statsmodels
- matplotlib
- seaborn

## Installation

Install required packages:

```bash
pip install pandas numpy statsmodels matplotlib seaborn
```

## Project Structure

```
.
├── retail_sales_analysis.py    # Main analysis script
├── generate_sample_data.py     # Sample data generator
├── retail_sales.csv            # Input data file
└── README.md                   # This file
```

## Usage

### Step 1: Generate Sample Data (Optional)

If you don't have your own data, generate sample data:

```bash
python generate_sample_data.py
```

This creates `retail_sales.csv` with 2 years of synthetic daily sales data.

### Step 2: Run the Analysis

Execute the main analysis script:

```bash
python retail_sales_analysis.py
```

## Data Format

The input CSV file (`retail_sales.csv`) should have the following structure:

| Date       | Sales   |
|------------|---------|
| 2023-01-01 | 1234.56 |
| 2023-01-02 | 1456.78 |
| ...        | ...     |

- **Date**: Date in YYYY-MM-DD format
- **Sales**: Numeric sales value

## Analysis Components

### 1. Data Loading & Preprocessing
- Loads CSV data
- Converts date column to datetime
- Sets date as index
- Handles missing values using forward fill

### 2. Exploratory Data Analysis
- Plots raw time series
- Visual identification of patterns
- Summary statistics

### 3. Time Series Decomposition
- Additive decomposition model
- Extracts three components:
  - **Trend**: Long-term direction
  - **Seasonality**: Repeating patterns
  - **Residual**: Random noise

### 4. Autocorrelation Analysis
- **ACF (Autocorrelation Function)**: Shows correlation with lagged values
- **PACF (Partial Autocorrelation Function)**: Shows direct relationships
- Helps identify AR and MA components for forecasting

### 5. Stationarity Check
- Augmented Dickey-Fuller (ADF) test
- Tests null hypothesis: series has unit root (non-stationary)
- Provides test statistic, p-value, and critical values
- Clear interpretation of results

## Output

The script generates:
- Multiple visualization plots
- Statistical test results
- Textual interpretations for each analysis step
- Clear conclusions about data characteristics

## Interpretation Guide

### Stationarity
- **p-value ≤ 0.05**: Series is stationary (ready for modeling)
- **p-value > 0.05**: Series is non-stationary (needs differencing)

### ACF/PACF
- Spikes outside shaded region are statistically significant
- Slow decay in ACF suggests non-stationarity
- Sharp cutoff helps identify model order

### Decomposition
- **Trend**: Indicates business growth or decline
- **Seasonality**: Reveals recurring patterns for planning
- **Residual**: Should appear random (white noise)

## Customization

Adjust parameters in the script:

```python
# Change seasonal period (7=weekly, 30=monthly, 365=yearly)
decomposition = decompose_time_series(df, period=7)

# Change number of lags in ACF/PACF
analyze_autocorrelation(df, lags=40)
```

## Next Steps

After this analysis, you can:
1. Apply differencing if series is non-stationary
2. Build forecasting models (ARIMA, SARIMA, Prophet)
3. Perform residual diagnostics
4. Generate future predictions

## Notes

- No forecasting models are included (analysis only)
- All plots display inline
- Code is modular and well-commented
- Follows Python best practices

## License

This project is provided as-is for educational and analytical purposes.
