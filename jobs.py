"""CLI only. Each stock is updated atomically, with a database lock across writers."""

import argparse
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
import os
import sqlite3
from contextlib import closing
from zoneinfo import ZoneInfo

import pandas as pd

from market import Demo, PersonalYahoo, STOCKS, START, COLUMNS, HORIZONS
from predictor import evaluate, load_artifacts, ARTIFACT
from store import transaction, sql, migrate, now, personal

IST = ZoneInfo("Asia/Kolkata")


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


def save_bars(db, symbol, bars, stamp):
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
        bars.index[-1].date().isoformat(),
    )


def resolve(db, symbol, stamp):
    pending = sql(
        db,
        """SELECT f.id,f.origin,f.point,f.low,f.high,b.close
        FROM forecasts f JOIN bars b ON f.symbol=b.symbol AND b.session=f.target
        WHERE f.symbol=? AND f.resolved IS NULL""",
        symbol,
    ).fetchall()
    for row in pending:
        actual, point, origin = (
            Decimal(str(row[k])) for k in ("close", "point", "origin")
        )
        correct = (actual > origin) - (actual < origin) == (point > origin) - (
            point < origin
        )
        covered = (
            None if row["low"] is None else row["low"] <= row["close"] <= row["high"]
        )
        sql(
            db,
            """UPDATE forecasts SET actual=?,resolved=?,error=?,correct=?,covered=?
            WHERE id=? AND resolved IS NULL""",
            float(actual),
            stamp.isoformat(),
            float(abs(point - actual)),
            correct,
            covered,
            row["id"],
        )
    return len(pending)


def publish(db, symbol, bars, provider, artifacts):
    cutoff = bars.index[-1].date()
    future = provider.sessions(cutoff + timedelta(days=1), cutoff + timedelta(days=21))
    if len(future) < max(HORIZONS):
        raise ValueError("Insufficient future calendar")
    for h in HORIZONS:
        artifact = artifacts[str(h)]
        version = artifact["version"]
        existing = sql(
            db,
            "SELECT results FROM evaluations WHERE symbol=? AND version=? AND cutoff=?",
            symbol,
            version,
            str(cutoff),
        ).fetchone()
        target = future[h - 1].date()
        if existing:
            results = json.loads(existing["results"])
        else:
            results = create_run(db, symbol, bars, artifact, h, target)
        timestamp = now()
        if timestamp >= datetime.combine(future[0].date(), time(9, 15), IST):
            continue
        for model, result in results.items():
            f = result["forecast"]
            parts = (symbol, model, str(h), str(target))
            sql(
                db,
                """INSERT INTO forecasts (id,symbol,model,version,cutoff,generated,
                target,horizon,origin,point,low,high) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(symbol,model,horizon,target) DO NOTHING""",
                "/".join(parts),
                symbol,
                model,
                version,
                str(cutoff),
                timestamp.isoformat(),
                str(target),
                h,
                float(f["origin"]),
                f["point"],
                f["low"],
                f["high"],
            )


def create_run(db, symbol, bars, artifact, h, target):
    version = artifact["version"]
    cutoff = bars.index[-1].date()
    results = evaluate(bars, artifact, h, target)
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
        "INSERT INTO evaluations VALUES (?,?,?,?,?)",
        symbol,
        version,
        str(cutoff),
        timestamp.isoformat(),
        json.dumps(results, allow_nan=False),
    )
    return results


def update(symbol, provider, artifacts, command="run"):
    stamp = now()
    local = stamp.astimezone(IST)
    end = local.date() - timedelta(days=local.hour < 17)
    with transaction(write=True) as db:
        sql(
            db,
            "INSERT INTO stocks VALUES (?,?,?) ON CONFLICT DO NOTHING",
            symbol,
            STOCKS[symbol],
            provider.name,
        )
        if (
            sql(db, "SELECT source FROM stocks WHERE symbol=?", symbol).fetchone()[
                "source"
            ]
            != provider.name
        ):
            raise ValueError("Use separate databases for each source")
        if command in ("run", "refresh"):
            last = sql(
                db, "SELECT MAX(session) AS last FROM bars WHERE symbol=?", symbol
            ).fetchone()["last"]
            start = date.fromisoformat(str(last)) if last else START
            if isinstance(provider, PersonalYahoo) and last:
                start = max(START, start - timedelta(days=10))
            if start <= end:
                bars = provider.fetch(symbol, start, end)
                save_bars(db, symbol, bars, stamp)
        resolved = resolve(db, symbol, stamp) if command in ("run", "resolve") else 0
        if command in ("run", "forecast"):
            publish(db, symbol, read_bars(db, symbol), provider, artifacts)
        print(symbol, command, "resolved", resolved, flush=True)


def refresh_personal(symbol, provider):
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
    parser.add_argument(
        "command", choices=["migrate", "run", "refresh", "resolve", "forecast"]
    )
    parser.add_argument("--symbol", choices=STOCKS)
    args = parser.parse_args()
    migrate()
    if args.command == "migrate":
        return
    private = personal()
    if private and args.command not in ("run", "refresh"):
        parser.error("Use run or refresh for the private historical feed")
    provider = PersonalYahoo(os.getenv("NSE_CALENDAR")) if private else Demo()
    artifacts = None if private else load_artifacts(ARTIFACT)
    failed = []
    for symbol in [args.symbol] if args.symbol else STOCKS:
        try:
            if private:
                refresh_personal(symbol, provider)
            else:
                update(symbol, provider, artifacts, args.command)
        except Exception as exc:
            print(symbol, "failed", type(exc).__name__, flush=True)
            failed.append(symbol)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
