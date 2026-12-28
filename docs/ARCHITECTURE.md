# Architecture

```mermaid
flowchart LR
    Train[Offline Keras and sklearn] --> Weights[Trusted JSON weights]
    Weights --> Job[Python jobs]
    Provider[Demo or private provider] --> Job
    Job --> DB[(Neon PostgreSQL)]
    DB --> Flask[Flask and Gunicorn]
    Flask --> UI[Dashboard and canvas charts]
    Flask --> Research[Evidence selector]
    Research --> Flask
```

In demo mode the web app serves one Jinja shell and a JSON dashboard. The browser selects a symbol, peer, range, horizon and model. Flask validates these values and caches per-symbol snapshots for one minute. Indicator and risk calculations run on historical bars. The browser renders charts locally. Forecasts and backtests are read from saved evaluation runs.

The CLI validates sessions, updates overlapping OHLCV rows and resolves pending targets against matching bars. It evaluates both horizons and publishes forecasts only before the first future session. A transaction per symbol isolates failures. PostgreSQL uses a transaction advisory lock and local SQLite uses an immediate write transaction. Rerunning a job reuses existing evaluations and leaves issued records intact.

Stocks own price and refresh histories. Model versions hold training metadata. Evaluations join a stock, version and cutoff, with model results stored as JSON text. The forecast ledger references a run and enforces unique stock, model, horizon and target combinations. Outcomes are written once. Aggregates are calculated from resolved rows at read time. The latest 100 records are displayed, with aggregation bounded to the latest 2,000 stock records.

Research builds an allowlist of facts from the same dashboard query. An optional OpenAI Responses request selects up to three topic identifiers through a strict JSON schema. The server validates those identifiers and renders only its own facts. The input has no route to SQL, commands or URLs. The local classifier in `intent.py` ranks reference questions using TF-IDF cosine similarity. It handles missing credentials and provider failures. Unknown questions return an unavailable response. The application sends only the question and derived facts to the configured provider.
