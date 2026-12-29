"""GitHub Actions only. Fetch the public CC0 sample, never send recent data to Render."""

import os
import time
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote
from datetime import datetime, timezone

import requests

from archive import END
from providers import eligible
from market import NSECalendar, STOCKS

DATASET = "adityadeshmukh05/nifty500-daily-ohlcv"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/"
BASE = "https://marketlens-ai-sachin.onrender.com"
AUDIENCE = BASE + "/internal/refresh"


def read_sample(path, stamp):
    import duckdb

    end = eligible(stamp)
    days = set(NSECalendar().days.date)
    result = {s: [] for s in STOCKS}
    with duckdb.connect(config={"threads": 1, "memory_limit": "192MB"}) as db:
        db.execute("SET autoinstall_known_extensions=false")
        db.execute("SET autoload_known_extensions=false")
        rows = db.execute(
            """SELECT symbol,CAST(date AS DATE),open,high,low,close,volume
            FROM read_parquet(?) WHERE symbol IN (SELECT unnest(?))
            AND date>? AND date<=? AND volume>0 AND isfinite(open) AND isfinite(high)
            AND isfinite(low) AND isfinite(close) AND isfinite(volume)
            ORDER BY date""",
            [str(path), list(STOCKS), datetime.fromisoformat(END), end],
        ).fetchall()
        for symbol, day, *values in rows:
            if day in days:
                result[symbol].append([day.isoformat(), *values])
    return {s: rows[-12:] for s, rows in result.items()}


def download(stamp):
    meta = requests.get(KAGGLE + "view/" + DATASET, timeout=25)
    meta.raise_for_status()
    info = meta.json()
    if info["licenseName"] != "CC0: Public Domain" or info["ref"] != DATASET:
        raise ValueError("Review data source or license")
    version = int(info["currentVersionNumber"])
    print("Kaggle release", version, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "daily.zip"
        with requests.get(
            KAGGLE + "download/" + DATASET,
            params={"datasetVersionNumber": version},
            stream=True,
            timeout=75,
        ) as response:
            response.raise_for_status()
            with archive.open("wb") as stream:
                for chunk in response.iter_content(1024**2):
                    stream.write(chunk)
                    if stream.tell() > 80_000_000:
                        raise ValueError("Unexpected download size")
        with zipfile.ZipFile(archive) as z:
            file = Path(folder) / "nifty500_ohlcv_raw.parquet"
            if z.getinfo(file.name).file_size > 150_000_000:
                raise ValueError("Unexpected file size")
            file.write_bytes(z.read(file.name))
        return read_sample(file, stamp)


def send(symbol, batch):
    identity = requests.get(
        os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"],
        params={"audience": AUDIENCE},
        headers={
            "Authorization": "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
        },
        timeout=20,
    )
    identity.raise_for_status()
    response = requests.post(
        AUDIENCE + "/" + quote(symbol, safe=""),
        json=batch,
        headers={"Authorization": "Bearer " + identity.json()["value"]},
        timeout=90,
        allow_redirects=False,
    )
    response.raise_for_status()
    result = response.json()
    if not result["verified"] or result["symbol"] != symbol:
        raise ValueError("Unexpected response")
    print(symbol, result["cutoff"], "eligible", result["eligible"], flush=True)
    return result["cutoff"] == result["eligible"]


def main():
    stamp = datetime.now(timezone.utc)
    batches = download(stamp)
    requests.get(BASE + "/health", timeout=100).raise_for_status()
    failed = []
    for symbol, rows in batches.items():
        for attempt in range(2):
            try:
                if not send(symbol, rows):
                    failed.append(symbol)
                break
            except (requests.RequestException, ValueError, KeyError) as error:
                print(symbol, type(error).__name__, flush=True)
                time.sleep(3)
        else:
            failed.append(symbol)
    if failed:
        raise SystemExit("Review missing or rejected sessions for " + ", ".join(failed))


if __name__ == "__main__":
    main()
