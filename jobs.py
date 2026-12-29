"""CLI only. Each stock is updated atomically, with a database lock across writers."""

import argparse
import json
import sqlite3
from contextlib import closing
from archive import histories, SOURCE, END

import pandas as pd

from providers import DailyProvider, private_provider
from market import STOCKS, COLUMNS, HORIZONS
from predictor import evaluate, load_artifacts, ARTIFACT
from store import transaction, sql, migrate, now, personal


def read_bars(db, symbol):
    rows = sql(
        db,
        """SELECT session,open,high,low,close,volume FROM bars
                     WHERE symbol=? ORDER BY session""",
        symbol,
    ).fetchall()
    return pd.DataFrame(
        [tuple(dict(r).values())[1:] for r in rows],
        columns=COLUMNS,
        index=pd.to_datetime([r["session"] for r in rows]),
    ).astype(float)


def save_bars(db, symbol, bars, stamp, latest=None):
    statement = """INSERT INTO bars VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(symbol,session) DO UPDATE SET open=excluded.open,high=excluded.high,
        low=excluded.low,close=excluded.close,volume=excluded.volume
        WHERE bars.close<>excluded.close OR bars.open<>excluded.open OR bars.high<>excluded.high
        OR bars.low<>excluded.low OR bars.volume<>excluded.volume"""
    if not isinstance(db, sqlite3.Connection):
        statement = statement.replace("?", "%s")
    if (
        not isinstance(db, sqlite3.Connection)
        and not sql(db, "SELECT 1 FROM bars WHERE symbol=? LIMIT 1", symbol).fetchone()
    ):
        with db.cursor() as cursor, cursor.copy("COPY bars FROM STDIN") as copy:
            for d, *row in bars.itertuples(name=None):
                copy.write_row((symbol, d.date(), *map(float, row[:4]), int(row[4])))
    else:
        with closing(db.cursor()) as cursor:
            cursor.executemany(
                statement,
                [
                    (symbol, d.date().isoformat(), *map(float, row[:4]), int(row[4]))
                    for d, *row in bars.itertuples(name=None)
                ],
            )
    sql(
        db,
        "INSERT INTO refreshes VALUES (?,?,?) ON CONFLICT DO NOTHING",
        symbol,
        stamp.isoformat(),
        latest or bars.index[-1].date().isoformat(),
    )


def create_run(db, symbol, bars, artifact, h):
    version = artifact["version"]
    cutoff = bars.index[-1].date()
    results = evaluate(bars, artifact, h)
    timestamp = now()
    metadata = {
        k: artifact[k]
        for k in (
            "cutoff",
            "validation_end",
            "trained",
            "target",
            "features",
            "window",
            "samples",
            "seed",
        )
    }
    sql(
        db,
        "INSERT INTO model_versions VALUES (?,?,?) ON CONFLICT DO NOTHING",
        version,
        h,
        json.dumps(metadata),
    )
    sql(
        db,
        "INSERT INTO evaluations VALUES (?,?,?,?,?) ON CONFLICT(symbol,version,cutoff) DO UPDATE SET generated=excluded.generated,results=excluded.results",
        symbol,
        version,
        str(cutoff),
        timestamp.isoformat(),
        json.dumps(results, allow_nan=False),
    )
    return results


def update(symbol, artifacts, provider: DailyProvider | None = None):
    bars = histories()[symbol]
    incoming = provider.fetch(symbol, now())[0] if provider else None
    with transaction(write=True) as db:
        sql(
            db,
            "INSERT INTO stocks VALUES (?,?,?) ON CONFLICT DO NOTHING",
            symbol,
            STOCKS[symbol],
            SOURCE,
        )
        if (
            sql(db, "SELECT source FROM stocks WHERE symbol=?", symbol).fetchone()[
                "source"
            ]
            != SOURCE
        ):
            raise ValueError("Refusing to mix sources")
        existing = read_bars(db, symbol)
        if existing.empty:
            save_bars(db, symbol, bars, now())
        elif not existing.iloc[: len(bars)].equals(bars.astype(float)):
            raise ValueError("History does not match the pinned research sample")
        if not existing.empty:
            bars = existing
        changed = False
        if incoming is not None and not incoming.empty:
            new = incoming.loc[~incoming.index.isin(bars.index)]
            if not new.empty:
                combined = pd.concat([bars, new]).sort_index()
                if combined.Close.pct_change().loc[END:].abs().max() > 0.30:
                    raise ValueError("Price discontinuity requires manual review")
                save_bars(db, symbol, new, now(), str(combined.index[-1].date()))
                changed = True
                bars = combined
        cutoff = str(bars.index[-1].date())
        for h in HORIZONS:
            artifact = artifacts[str(h)]
            if artifact["horizon"] != h:
                raise ValueError("Model horizon mismatch")
            current = sql(
                db,
                "SELECT results FROM evaluations WHERE symbol=? AND version=? AND cutoff=?",
                symbol,
                artifact["version"],
                cutoff,
            ).fetchone()
            if current and "projection" not in next(
                iter(json.loads(current["results"]).values())
            ):
                current = None
            if changed or not current:
                # Keep the seed evaluation plus one rolling result per version.
                # All historical errors are reproduced from the retained observations.
                if changed and not current:
                    sql(
                        db,
                        "UPDATE evaluations SET cutoff=? WHERE symbol=? AND version=? AND cutoff>? AND cutoff<?",
                        cutoff,
                        symbol,
                        artifact["version"],
                        END,
                        cutoff,
                    )
                create_run(db, symbol, bars, artifact, h)
    print(symbol, "verified", cutoff, flush=True)
    return cutoff


def refresh_personal(symbol, provider: DailyProvider):
    bars, info = provider.fetch(symbol, now())
    stamp = now()
    with transaction(write=True) as db:
        sql(
            db,
            "INSERT INTO stocks VALUES (?,?,?) ON CONFLICT DO NOTHING",
            symbol,
            info["name"],
            provider.name,
        )
        row = sql(db, "SELECT source FROM stocks WHERE symbol=?", symbol).fetchone()
        if row["source"] != provider.name:
            raise ValueError("Refusing to mix sources")
        previous = sql(
            db, "SELECT MAX(session) AS last FROM bars WHERE symbol=?", symbol
        ).fetchone()["last"]
        if previous and previous > str(bars.index[-1].date()):
            raise ValueError("Provider returned older history than the local cache")
        save_bars(db, symbol, bars, stamp)
        sql(
            db,
            """INSERT INTO private_feed VALUES (?,?,?,?)
            ON CONFLICT(symbol) DO UPDATE SET first_session=excluded.first_session,
            refreshed=excluded.refreshed, metadata=excluded.metadata""",
            symbol,
            str(bars.index[0].date()),
            stamp.isoformat(),
            json.dumps(info),
        )
    print(
        symbol,
        "last complete",
        bars.index[-1].date(),
        "missing",
        info["missing"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["migrate", "run", "refresh"])
    parser.add_argument("--symbol", choices=STOCKS)
    args = parser.parse_args()
    migrate()
    if args.command == "migrate":
        return
    private = personal()
    provider = private_provider() if private else None
    artifacts = None if private else load_artifacts(ARTIFACT)
    failed = []
    for symbol in [args.symbol] if args.symbol else STOCKS:
        try:
            if private:
                refresh_personal(symbol, provider)
            else:
                update(symbol, artifacts)
        except Exception as exc:
            print(symbol, "failed", type(exc).__name__, flush=True)
            failed.append(symbol)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
