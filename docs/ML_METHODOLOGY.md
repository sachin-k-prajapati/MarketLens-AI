# Data and evaluation

## Source

The public study uses [StockIQ OHLC Daily, version 3](https://www.kaggle.com/datasets/dilipreddy12/stockiq-ohlc-daily/versions/3), published by dilipreddy12 on Kaggle under a CC0 label. It is a third-party historical archive of NSE securities. Prices follow the archive's OHLC convention in INR. Corporate action adjustments may differ from another provider. The code license does not determine rights to market data.

The original `ohlc_5y_daily.parquet` file has SHA-256 `7a8f8e08b99001772fdfaad6a2caf7dbf830ca3406458d59bf87dcd3313415e5`. The repository contains a compressed sample for the 18 symbols in `market.STOCKS`, ordered by instrument and date. Each stock has 1,233 observations between 29 November 2021 and 27 November 2026.

We excluded 18 March 2025, 8 September 2025 and 15 January 2026 across all stocks because at least one series reported zero volume. The archive omits the 8 November 2026 special session. No prices were interpolated. A horizon counts available observations, which can span a gap. The importer checks the sample digest, dates, volumes and OHLC bounds. A date guard keeps recent observations outside the public study.

## Experiment

1. Train on targets through 31 December 2025. Each horizon uses a separate set of weights shared across stocks. Features are computed independently per instrument. The scaler fits only the training inputs.
2. Calibrate through 30 June 2026. Estimate the 5th and 95th percentiles of return residuals by stock, model and horizon. The resulting ranges are empirical and can miss their nominal 90% coverage.
3. Freeze weights and replay later observations. There are 103 one-session and 99 five-session targets per stock. Each prediction uses a window ending before its target. The final target is 27 November 2026 for both horizons.

The target is the fractional change in the closing price over the horizon. Persistence predicts zero change. Ridge and gradient boosting use the final observation's transformed features. The Bi-LSTM reads 60 observations in both directions within that historical window. The exporter checks predictions against scikit-learn and TensorFlow before writing numeric weights.

The performance view reports mean absolute error, root mean squared error, mean absolute percentage error, direction agreement and interval coverage. A positive MAE improvement means the model beat persistence on the selected sample. Direction treats a flat price as a separate outcome. Price levels make rupee errors larger for expensive stocks. Overlapping five-session windows are dependent.

## Scope

The current stock list and historical adjustments can introduce selection and revision bias. Historical replay cannot establish live profitability. The private workflow uses adjusted Yahoo Finance data, separate models and a separate database. Its prices and results never enter the public comparison.
