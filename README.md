# MarketLens AI

[Open the public demo](https://marketlens-ai-sachin.onrender.com) · [Architecture](docs/ARCHITECTURE.md) · [ML methodology and measured results](docs/ML_METHODOLOGY.md) · [Operations](docs/OPERATIONS.md) · [Interview guide](docs/INTERVIEW_GUIDE.md)

MarketLens AI is a Flask research dashboard by Sachin Prajapati. It compares persistence, Ridge, gradient boosting and a Bi-LSTM for one- and five-session returns. The public demo uses **synthetic weekday OHLCV** for 18 NSE symbols. Prices, forecast errors and indicators measure simulated data. Educational use only.

![MarketLens overview with synthetic data](docs/overview.png)

## Features

- Search stocks, view candlesticks and volume, compare returns and risk, and inspect RSI, MACD, SMA, ATR and Bollinger Bands.
- Compare held-out MAE, RMSE, MAPE, direction and interval coverage. Inspect Ridge and tree contributions.
- Track issued forecasts separately from backtests. The ledger resolves each target once and calculates performance from observed outcomes.
- Ask the research copilot about the selected stock or peer. Optional OpenAI topic selection uses verified evidence. The default is a deterministic summary.

## Run locally

Use Python 3.12 and a clean virtual environment. The checked-in numeric weights are sufficient for inference.

```sh
python -m venv .venv
# Activate .venv using your shell
python -m pip install -r requirements-dev.txt
python jobs.py run
python -m flask --app app run
```

Open http://127.0.0.1:5000. The first job creates a local SQLite database and seeds the demo. For PostgreSQL set `DATABASE_URL` in the environment or a private `.env` based on `.env.example`. Run `python jobs.py migrate` before seeding. Production requires PostgreSQL.

```sh
python -m pytest -q
ruff check .
node --check static/js/dashboard.js
```

Offline training uses `pip install -r requirements-train.txt` and `python train.py`. This replaces the bundled demo artifact after parity checks. Run `python jobs.py run` to calculate fresh evaluation results. Existing issued forecasts retain their original version. The web server reads saved evaluations and never trains on a request.

## Deployment

The Render service uses Gunicorn, Neon PostgreSQL and the free plan. Configure the private database URL, then use the build and startup commands in `render.yaml`. The scheduled workflow requires the default branch and the approved service URL. See the operations guide for setup, recovery, and the first-run checks.

The public feed is separate from the optional [personal Yahoo provider](https://github.com/ranaroussi/yfinance). The simulation excludes exchange holidays and corporate actions. A separate authorized calendar and private model artifacts are needed for personal data. Historical performance carries no guarantee of future returns.
