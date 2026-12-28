# MarketLens AI · Private recovery

The last pre-upgrade revision is `e7db386`. The original model and scaler blobs match that revision. The backup branch `backup/marketlens-b852557` preserves the upgrade. Recovery is isolated on `recovery/private-nse`. No deployment or remote changes were made.

## What went wrong

- The upgraded job defaulted to seeded weekday prices and the dashboard attached NSE labels to the simulation. Both charts and forecasts used that simulation. It was labeled synthetic. The private route required a calendar and separately trained artifacts even for price retrieval. The original application combined a history series with a separate current-price field.
- The upgraded snapshot required two model runs and 252 bars before displaying a stock. It read evaluations by generation time without checking the price cutoff. A cached response could survive a refresh. The calendar assumed weekdays, overlooking exchange holidays and special sessions.
- The original loader always selected H5. The legacy seven-day output used a misleading accuracy transformation and a heuristic confidence score. The original source refers to 52-week highs and lows but actually computes 52 sessions. That calculation is retained exclusively for compatibility.
- The Yahoo response contained a zero-volume placeholder on January 15, 2026. The NSE had closed that day. The special November 8 session was missing. The newest row, December 28, had no close. The market timestamp alone cannot establish a completed close.

## Recovered private path

`market.py` verifies the .NS ticker, NSE, INR, timezone and company metadata. It requests one year of daily Yahoo OHLCV with auto_adjust=True. `jobs.py` validates complete bars, filters non-sessions and imports a full window to accommodate revisions. `store.py` separates the local cache at `private/nse-adjusted.db` from demo and production. `app.py` reads that snapshot and returns null for unavailable indicators. The browser displays the latest complete bar, missing sessions, chart and table from the same API. No synthetic fallback is used.

`legacy.py` checks original artifacts against Git blob IDs, then loads the Keras model and matching scalers. It reconstructs the original 15 features, validates the 60-session windows and inverse transformation, and aligns seven one-session estimates with their observed closes. The private app suppresses current predictions when the latest close is missing, the target session already opened or recent closes exceed the original scaling range.

The original training split, adjustment settings and scaler feature names are unavailable. The replay therefore illustrates model behavior only. The existing CSV metrics could not be independently reproduced. GenAI, extra models, simulated performance and the public ledger are disabled in private mode.

## Local use

Use Python 3.12. Install `requirements-private.txt`, run `python jobs.py run` and then `python app.py`. Open http://127.0.0.1:5000. Refresh with `python jobs.py refresh` or append `--symbol TCS`. The original virtual environment used yfinance 0.2.58 during verification. The default private calendar covers December 29, 2025 through December 31, 2027. Supply an updated NSE calendar through `NSE_CALENDAR` for additional dates. Private history is for local research only.

The calendar uses NSE capital-market circulars [2026 holidays](https://nsearchives.nseindia.com/content/circulars/CMTR71775.pdf), [January 15 closure](https://nsearchives.nseindia.com/content/circulars/CMTR72260.pdf), [November 8 special session](https://nsearchives.nseindia.com/content/circulars/CMTR76941.pdf) and [2027 holidays](https://nsearchives.nseindia.com/content/circulars/CMTR78111.pdf).
