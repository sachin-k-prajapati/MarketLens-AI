# MarketLens AI

[Open the dashboard](https://marketlens-ai-sachin.onrender.com) · [Model evaluation](docs/ML_METHODOLOGY.md) · [Historical data](https://www.kaggle.com/datasets/dilipreddy12/stockiq-ohlc-daily/versions/3) · [CI](https://github.com/sachin-k-prajapati/MarketLens-AI/actions/workflows/ci.yml)

MarketLens compares model estimates with the actual closing prices of **18 NSE stocks**. Pick a stock, choose a one- or five-session horizon, and inspect what the model could have predicted from earlier observations.

![Reliance Industries price history and Ridge prediction compared with the actual close](docs/overview.png)

## Results

The public study covers **29 November 2021 through 27 November 2026**. The table reports mean absolute error in rupees, averaged equally across stocks on held-out targets. Persistence carries the previous observed close forward.

| Model | One session | Five sessions |
| --- | ---: | ---: |
| Persistence | 28.209 | 65.539 |
| Ridge regression | **28.204** | 66.079 |
| Gradient-boosted trees | 28.415 | 67.039 |
| Bidirectional LSTM | 28.464 | **64.580** |

The one-session difference is less than one paisa on average. Results vary by stock and period. These are retrospective predictions on a fixed historical sample. The dashboard does not supply current quotes or investment recommendations.

## Explore

- **Stock analytics** shows candles, volume, moving averages, RSI, MACD, volatility and drawdowns.
- **Forecast explorer** shows the input cutoff, prediction, observed close, error and estimated interval. Ridge and boosted trees include feature contributions.
- **Performance** lists every held-out prediction. **Compare** aligns two stocks on the same observations.
- **Research copilot** uses a local TF-IDF classifier to select evidence. Flask calculates the figures. No API key is required.

## Run locally

Use Python 3.12 in a virtual environment. Set `DATA_MODE=archive` in a local `.env` file and leave `DATABASE_URL` unset for SQLite.

```sh
python -m pip install -r requirements.txt
python jobs.py run
python app.py
```

Open [localhost:5000](http://127.0.0.1:5000). To retrain the public models, install `requirements-train.txt`, run `python train.py` and repeat the import. Restart the server after replacing weights.

Private research uses `DATA_MODE=personal`, `requirements-private.txt`, a separate local database and the original per-stock models. Run the same import and server commands. Production rejects that mode.

## Verification

Install `requirements-dev.txt` and run the checks below. The suite reproduces each final prediction after removing the target observations.

```sh
python -m pytest -q
ruff check .
node --check static/js/dashboard.js
```

Render runs Flask and Gunicorn with Neon PostgreSQL. The signed weekday workflow checks the pinned data and evaluation versions. New dates require a reviewed archive release.

[Contributing](.github/CONTRIBUTING.md) · [Code license](LICENSE) · [Data provenance](docs/ML_METHODOLOGY.md)

Sachin Prajapati
