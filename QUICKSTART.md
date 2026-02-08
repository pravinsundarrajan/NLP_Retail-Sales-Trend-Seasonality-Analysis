# Quick Start Guide

## Get Started in 3 Steps

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data (if needed)

```bash
python generate_sample_data.py
```

### 3. Run the Analysis

```bash
python retail_sales_analysis.py
```

## What You'll See

The analysis will display:

1. **Data Summary** - Statistics and data quality checks
2. **Raw Time Series Plot** - Visual overview of sales data
3. **Decomposition Plots** - Trend, seasonality, and residuals
4. **ACF/PACF Plots** - Autocorrelation analysis
5. **Stationarity Test** - ADF test results and interpretation

## Using Your Own Data

Replace `retail_sales.csv` with your own file containing:
- Column 1: `Date` (YYYY-MM-DD format)
- Column 2: `Sales` (numeric values)

Example:
```csv
Date,Sales
2023-01-01,1234.56
2023-01-02,1456.78
2023-01-03,1389.45
```

## Troubleshooting

**Issue**: Module not found error
**Solution**: Run `pip install -r requirements.txt`

**Issue**: File not found error
**Solution**: Ensure `retail_sales.csv` exists in the same directory

**Issue**: Date parsing error
**Solution**: Check that dates are in YYYY-MM-DD format

## Need Help?

Check the main README.md for detailed documentation and customization options.
