# Forecast evaluation

The demo generates seeded synthetic INR OHLCV for 18 NSE labels. Each symbol has a stable weekday history starting 4 January 2021. The random innovations, drift and volume are simulated. Results measure this simulation only. The legacy H5/Keras files and pickled scalers lack verifiable data cutoffs and are excluded from serving.

## Training and evaluation

`train.py` pools symbols and fits two separate model sets, one per horizon. The target is the direct return `close[t+h] / close[t] - 1`. Multiplying the predicted return plus one by the origin close produces the price. Direct targets avoid recursive error accumulation. The input contains 15 causal features. Close, SMA 12/26/50, Bollinger bounds and 252-session extremes are relative to SMA50. ATR and MACD signal are relative to close. Other inputs include RSI, stochastic, normalized OBV change, daily return and direction. The first 252 observations warm up the features.

The scaler uses training rows only. Each horizon has these models.

- Persistence predicts zero return.
- Ridge uses the final standardized vector with alpha 30.
- Gradient boosting uses 40 depth-two trees, rate 0.05 and minimum leaf size 50.
- Keras Bi-LSTM reads 60 observed rows in both directions, with 16 units per direction and a linear output. Adam uses 0.002, four epochs, batches of 128 and no shuffling. Seed 42. Bidirectionality stays inside the observed input.

The last training target is 31 December 2025. Validation starts at that origin and ends with targets through 30 June 2026. The test starts at the latter origin. Samples crossing the boundaries are purged. The job evaluates each subsequent origin with fixed weights. The final training samples number 17,856 and 17,784 for horizons one and five respectively. Training checks the JSON export against the original estimators and Keras.

Each symbol, model and horizon uses the 5th and 95th percentiles of validation return residuals. At least 60 are required. The price bounds use the origin close and a floor of zero. Held-out coverage measures the realized fraction inside these bounds. Overlapping forecasts and changing volatility limit interpretation. This is an empirical range with no coverage guarantee.

## Measured synthetic holdout through 28 December 2026

Equal-weight means of each symbol's MAE in INR and realized coverage. Each symbol contributes 129 one-session and 125 five-session outcomes. Versions d86cce2ba639 and c60ce5c22a51.

| Model | 1-session MAE | Coverage | 5-session MAE | Coverage |
|---|---:|---:|---:|---:|
| Persistence | 15.147 | 88.80% | 35.481 | 87.24% |
| Ridge | 15.159 | 88.76% | 35.657 | 87.29% |
| Boosted trees | 15.163 | 88.89% | 35.632 | 87.47% |
| Bi-LSTM | 15.180 | 88.63% | 35.598 | 87.60% |

Persistence won both aggregate comparisons. MAE is mean absolute error. RMSE takes the square root of the mean squared error. MAPE uses absolute errors divided by observed price. Direction compares the signs of price changes, with ties as a separate class. Improvement is 100 times one minus the ratio of model MAE to persistence MAE. It is undefined for a zero baseline error.

Ridge decomposes the return into its intercept and standardized inputs times coefficients. Tree contributions sum the changes in node means along each decision path, weighted by learning rate. This is a path-dependent attribution. It can distribute credit differently across correlated inputs. Both explanations describe the computation, with no causal interpretation. Neural attribution is unavailable.
