# Operations

## Service

Python 3.12.10, Flask and Gunicorn run on Render Singapore. A small numeric artifact is bundled with the source. The web worker needs neither TensorFlow nor scikit-learn. The first local two-stock dashboard request took about 51 ms, a cached repeat took 4 ms, and the process used 87 MiB RSS. Offline evaluation of both horizons for one symbol took 237 ms. These are single Windows measurements with local SQLite.

Set `PRODUCTION=1`, `DATABASE_URL` (Neon PostgreSQL, TLS), `OPENBLAS_NUM_THREADS=1`, and `PYTHON_VERSION=3.12.10`. Use the Render environment settings for secrets. Production defaults to `DATA_MODE=demo`. For a local demo explicitly set `DATA_MODE=demo` and optionally `LOCAL_DB`. Local runs otherwise default to private mode. Optional `LLM_PROVIDER=openai`, `LLM_MODEL` and `LLM_API_KEY` enable structured evidence selection. Set a provider spending limit first. Requests are capped at six per IP per minute and 30 provider calls per UTC day.

Build with `pip install -r requirements.txt && python jobs.py run`. Start with `gunicorn --threads 4 --workers 1 --timeout 60 --bind 0.0.0.0:$PORT app:app`. Check `/health`, `/ready`, `/api/stocks`, and `/api/dashboard?symbol=TCS&horizon=5`. Readiness requires all 18 symbols. Keep production and local databases separate.

## Jobs

- `python jobs.py migrate` applies the idempotent SQL in migrations. Back up before future schema changes.
- `python jobs.py refresh` imports complete daily bars after 17:00 IST. The demo uses weekdays only.
- `python jobs.py resolve` matches pending records to observed session closes.
- `python jobs.py forecast` publishes both horizons. The ledger only accepts new issues before the first future session opens at 09:15 IST.
- `python jobs.py run` combines these operations. Add `--symbol TCS` to rerun one stock. A failed symbol rolls back. Aggregates are recalculated from resolved records at read time.

The GitHub Actions workflow runs weekdays at 12:19 UTC (17:49 IST). It also runs manually from main. Each call carries a short-lived GitHub OIDC token. The server checks signing keys, issuer, audience, expiry, repository ID, branch, workflow and event. No database secret is shared with Actions. For a fork, update the identity constants in scheduler.py and the service URL in refresh.yml. Confirm that GitHub Actions is enabled and the workflow exists on the default branch. Inspect the action log for per-symbol errors and retry failed runs. GitHub may delay runs or disable schedules after inactivity.

## Maintenance

The public service uses a separate source and database from private data. For personal use install `requirements-private.txt`, set `DATA_MODE=personal` and leave `DATABASE_URL` unset. The original models use the bundled session calendar. Set `NSE_CALENDAR` to a sorted ISO date list for other periods. See [private data verification](RECOVERY.md). Use a local-only server. Check corporate action revisions and exchange coverage before use. Never serve personal data publicly.

Track the refresh timestamp, stale flag, pending forecasts, held-out coverage and MAE. Check Render logs for a failed build and Neon usage for connection limits. A missing provider key or outage uses the local evidence model. On database failures restore a verified backup into a separate project and repoint the private URL. Use periodic encrypted `pg_dump` backups and validate restores. The ledger cannot be reconstructed from later backtests. Retain the matching Git revision and artifact for each deployment.

The [Render free plan](https://render.com/docs/free) sleeps after 15 idle minutes and shares 750 instance hours per workspace monthly. The [Neon free plan](https://neon.com/docs/introduction/plans) includes 100 CU-hours and 1 GB per project. The target cost is $0 inside allowances with the LLM disabled. Review usage and spending controls. Cold starts and suspended services can delay data availability.
