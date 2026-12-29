# Data and evaluation

## Source

The initial benchmark uses [StockIQ OHLC Daily, version 3](https://www.kaggle.com/datasets/dilipreddy12/stockiq-ohlc-daily/versions/3), published by dilipreddy12 on Kaggle under a CC0 label. It is a third-party historical archive of NSE securities. Prices follow the archive's OHLC convention in INR. Corporate action adjustments may differ from another provider. The code license does not determine rights to market data.

The original `ohlc_5y_daily.parquet` file has SHA-256 `7a8f8e08b99001772fdfaad6a2caf7dbf830ca3406458d59bf87dcd3313415e5`. The repository contains a compressed sample for the 18 symbols in `market.STOCKS`, ordered by instrument and date. Each stock has 1,233 observations between 29 November 2021 and 27 November 2026.

We excluded 18 March 2025, 8 September 2025 and 15 January 2026 across all stocks because at least one series reported zero volume. The archive omits the 8 November 2026 special session. No prices were interpolated. A horizon counts available observations, which can span a gap. The importer checks the sample digest, dates, volumes and OHLC bounds. A date guard keeps recent observations outside the public study.

## Experiment

1. Train on targets through 31 December 2025. Each horizon uses a separate set of weights shared across stocks. Features are computed independently per instrument. The scaler fits only the training inputs.
2. Calibrate through 30 June 2026. Estimate the 5th and 95th percentiles of return residuals by stock, model and horizon. The resulting ranges are empirical and can miss their nominal 90% coverage.
3. Freeze weights and replay later observations. There are 103 one-session and 99 five-session targets per stock. Each prediction uses a window ending before its target. The initial benchmark's final target is 27 November 2026 for both horizons.

The target is the fractional change in the closing price over the horizon. Persistence predicts zero change. Ridge and gradient boosting use the final observation's transformed features. The Bi-LSTM reads 60 observations in both directions within that historical window. The exporter checks predictions against scikit-learn and TensorFlow before writing numeric weights.

The performance view reports mean absolute error, root mean squared error, mean absolute percentage error, direction agreement and interval coverage. A positive MAE improvement means the model beat persistence on the selected sample. Direction treats a flat price as a separate outcome. Price levels make rupee errors larger for expensive stocks. Overlapping five-session windows are dependent.

## Scope

The current stock list and historical adjustments can introduce selection and revision bias. Historical replay cannot establish live profitability. The private workflow uses adjusted Yahoo Finance data, separate models and a separate database. Its prices and results never enter the public comparison.

## Daily operation

GitHub Actions checks the [Nifty 500 daily OHLCV dataset](https://www.kaggle.com/datasets/adityadeshmukh05/nifty500-daily-ohlcv) at 17:49 IST every calendar day because a 30-day release can fall on weekends. The workflow requires the publisher's CC0 label, downloads a versioned file via Kaggle's dataset API, filters to NSE sessions and sends the latest 12 available eligible rows per symbol with short-lived GitHub identity tokens. The service repeats date, volume, OHLC and price continuity checks. A session becomes eligible at 17:00 IST after 30 calendar days. The bundled exchange calendar extends through 2027. Review special sessions and extend it before expiry.

The initial sample and updates are third-party research datasets. The publisher's label alone cannot verify underlying exchange rights. See the [NSE data policy](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/NSE_DataUsageandSharingPolicy.pdf) and [SEBI education circular](https://www.sebi.gov.in/sebi_data/attachdocs/may-2026/1778242522289.pdf). No exchange endorsement or live quote service is implied. Prices retain each provider's adjustment convention. Compare the same date, currency and adjustment basis. A move above 30% in magnitude requires review.

Each stock updates in one transaction. Repeated rows leave stored closes intact. Late observations within the import window fill gaps. A missing latest session is flagged and the UI withholds that projection. A failed run keeps earlier data available. Inspect run logs for the affected symbol and rerun after the provider corrects the file. Older gaps need a reviewed backfill. Comparison charts use the intersection of available dates.

The seed evaluation and one rolling evaluation per version are retained. Daily scoring runs frozen weights without fitting on the target. The projection uses the latest available input window. The separately scored history uses a different cutoff for every target. Predictions generated after the actual market date are delayed research estimates. They cannot establish real-time profitability.

## Configuring optional providers

For local research only, set DATA_MODE=personal and PRIVATE_PROVIDER=yfinance or upstox. Upstox uses a separate SQLite database and a [read-only Analytics Token](https://upstox.com/developer/api-documentation/analytics-token/) in UPSTOX_ANALYTICS_TOKEN. Only daily NSE equity candles are requested. Its price basis has not been validated for the older Yahoo scalers, so private Upstox inference stays off.

For AI, confirm a free-only account and its active quotas in [Groq](https://console.groq.com/settings/limits) or [Google AI Studio](https://aistudio.google.com/rate-limit). Set FREE_TIER_CONFIRMED=1 and configure the selected provider's key in server secrets. See [.env.example](../.env.example) for model IDs. A flag cannot authenticate billing status. Leave it off on any billable account.

The local classifier routes questions. Only a compact delayed snapshot of indicators, close, horizon and estimates can go to the selected provider. One native tool call selects a qualitative direction and two indicator names from fixed lists. Flask rejects additional arguments, price overrides and multiple calls. The output budget is 512 tokens. A 15-minute cache and limits of two cloud attempts per minute and 20 per UTC day protect shared usage. The research endpoint permits six requests per IP per minute. Missing keys, timeouts or invalid outputs fall back to local rules. The fallback checks the close versus SMA50, RSI versus 50 and MACD versus its signal.
