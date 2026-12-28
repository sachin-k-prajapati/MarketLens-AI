# Interview guide

## Two-minute walkthrough

I built MarketLens AI to investigate whether a forecasting model can beat a simple baseline. The original dashboard loaded per-stock Keras models and showed a rule-based confidence score. I replaced that with a reproducible training pipeline, a chronological evaluation and a ledger for forecasts issued before outcomes arrive.

The public demo uses synthetic OHLCV for 18 NSE symbols because redistribution rights are a separate concern. I compute indicators from past observations and train Ridge, gradient boosting and a bidirectional LSTM for direct one- and five-session returns. A persistence model repeats the last close. I calibrated empirical intervals on a separate validation period and checked coverage on later observations. Persistence had the lowest average error at both horizons in the demo.

The scheduled Python job writes prices, model runs and forecasts to PostgreSQL. A unique constraint prevents double issuance. Flask serves an interactive dashboard from the stored results. I export numeric weights and check parity with Keras and scikit-learn so the web server can run without their training dependencies. The copilot selects verified evidence. It has a deterministic fallback and a daily request cap.

## Questions

**Why a bidirectional network?** The two directions process the same 60 observed sessions. The window ends at the origin. The next observation is a label and never enters that window.

**Why direct returns?** They allow pooled learning across different price levels. Each horizon learns its own target without feeding predicted prices back into future inputs.

**What prevents leakage?** Features use causal windows, scaling is fitted on training samples, and labels crossing a split boundary are excluded. The held-out period is evaluated without retraining.

**Why store an issue ledger?** A backtest can be reproduced after the fact. A timestamped record documents when the forecast was actually issued and preserves its original value when the outcome arrives.

**What happens if a job fails?** The current symbol rolls back. Successful symbols survive. The next run can fill missing observations and resolve older pending forecasts.

**Can the LLM make up a price?** It can choose only approved topic identifiers. The server renders the numbers from the selected dashboard snapshot. User input never becomes a query or a command.

**What would change with an authorized market feed?** I would validate the exchange calendar, adjustment conventions and point-in-time availability, retrain with a new cutoff and measure performance on a fresh holdout.
