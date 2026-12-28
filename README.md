# MarketLens AI

[Open the dashboard](https://marketlens-ai-sachin.onrender.com) · [Evaluation results](docs/ML_METHODOLOGY.md) · [Architecture](docs/ARCHITECTURE.md) · [Operations](docs/OPERATIONS.md)

**Can a forecasting model beat yesterday’s close?** MarketLens compares Ridge regression, gradient-boosted trees and a bidirectional LSTM with a persistence baseline. It records forecasts before their target sessions and scores them when observations arrive.

The public workspace uses **synthetic daily prices** for 18 NSE symbols. Private research uses adjusted Yahoo Finance history in a separate local database.

![MarketLens dashboard with a candlestick chart, forecast interval and model comparison](docs/overview.png)

## What the experiment found

Across 18 simulated series through 28 December 2026, persistence had the lowest mean absolute error at both horizons. Each series contributed 129 one-session and 125 five-session predictions. The estimates below average the per-series errors in simulated INR.

| Model | Next session | Five sessions |
| --- | ---: | ---: |
| Persistence | **15.15** | **35.48** |
| Ridge | 15.16 | 35.66 |
| Gradient boosting | 15.16 | 35.63 |
| Bi-LSTM | 15.18 | 35.60 |

The estimated 90% ranges covered 87.2–88.9% of held-out observations. The [methodology](docs/ML_METHODOLOGY.md) explains the time split, residual calibration and attribution. These figures describe a simulation.

## Explore the dashboard

- **Analytics** — inspect daily candles, volume, moving averages, Bollinger bands, RSI and MACD. Compare two stocks from a common starting value.
- **Forecast explorer** — change the model or horizon. Inspect historical estimates, uncertainty and signed contributions for Ridge and boosted trees.
- **Performance** — review the held-out backtest and the separate ledger of timestamped forecasts. Pending records stay out of outcome metrics.
- **Research copilot** — ask “Which model had the lowest error?” or “Compare volatility.” A local TF-IDF nearest-neighbour classifier selects evidence from the current dashboard. An optional OpenAI integration can select the same evidence. Flask supplies every figure.

## Run locally

Use Python 3.12 in an activated virtual environment. The demo includes numeric weights and preprocessing parameters.

```sh
python -m pip install -r requirements.txt
```

Set `DATA_MODE=demo` in a local `.env` file. Leave `DATABASE_URL` unset for SQLite.

```sh
python jobs.py run
python app.py
```

Open [localhost:5000](http://127.0.0.1:5000). To use the private NSE workflow, install `requirements-private.txt` and set `DATA_MODE=personal`. Run the same commands. Private mode uses the original per-symbol models, reports incomplete sessions and withholds stale forecasts. See [data verification](docs/RECOVERY.md) and the [provider’s terms](https://github.com/ranaroussi/yfinance).

## Engineering

Flask serves cached evaluations from PostgreSQL. The weekday GitHub Actions job authenticates to Render with short-lived OIDC tokens. Each symbol refresh runs in a transaction. The database enforces unique forecast issues. TensorFlow and scikit-learn run offline for demo training.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
node --check static/js/dashboard.js
```

For offline demo training, run `python train.py` and then `python jobs.py run` in demo mode. The exporter checks Keras and scikit-learn predictions against the numeric inference code before replacing the artifact.

[Deployment and recovery](docs/OPERATIONS.md) · [Contributing](.github/CONTRIBUTING.md) · [License](LICENSE)

Built by Sachin Prajapati for educational research.
