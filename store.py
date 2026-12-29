"""One connection per transaction. SQLite is for local development only."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import sqlite3

from dotenv import load_dotenv
from market import ROOT

load_dotenv(ROOT / ".env")


def now():
    return datetime.now(timezone.utc)


def personal():
    mode = os.getenv(
        "DATA_MODE", "archive" if os.getenv("PRODUCTION") == "1" else "personal"
    )
    # Older Render configurations used this name. Both serve the same archive.
    if mode == "demo" and os.getenv("PRODUCTION") == "1":
        mode = "archive"
    if mode not in {"personal", "archive"}:
        raise ValueError("Unknown data mode")
    if mode == "personal" and os.getenv("PRODUCTION") == "1":
        raise RuntimeError("Personal data is local only")
    return mode == "personal"


def connection():
    if personal():
        if os.getenv("DATABASE_URL"):
            raise RuntimeError("Use a separate local database for personal data")
        path = (
            ROOT
            / "private"
            / (
                "upstox.db"
                if os.getenv("PRIVATE_PROVIDER") == "upstox"
                else "nse-adjusted.db"
            )
        )
        path.parent.mkdir(exist_ok=True)
        db = sqlite3.connect(path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db
    url = os.getenv("DATABASE_URL")
    if url:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(
            url,
            row_factory=dict_row,
            connect_timeout=8,
        )
    if os.getenv("PRODUCTION") == "1":
        raise RuntimeError("Production requires DATABASE_URL")
    db = sqlite3.connect(os.getenv("LOCAL_DB", ROOT / "archive.db"), timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def sql(db, statement, *args):
    if not isinstance(db, sqlite3.Connection):
        statement = statement.replace("?", "%s")
    return db.execute(statement, args)


@contextmanager
def transaction(write=False):
    db = connection()
    try:
        with db:
            if not isinstance(db, sqlite3.Connection):
                db.execute("SET LOCAL search_path TO marketlens_nse")
                db.execute("SET LOCAL statement_timeout = 30000")
                db.execute("SET LOCAL TIME ZONE 'UTC'")
            if write:
                if isinstance(db, sqlite3.Connection):
                    db.execute("BEGIN IMMEDIATE")
                elif not db.execute(
                    "SELECT pg_try_advisory_xact_lock(716924)"
                ).fetchone()["pg_try_advisory_xact_lock"]:
                    raise RuntimeError("Another market job is active")
            yield db
    finally:
        db.close()


def migrate():
    with transaction(write=True) as db:
        if not isinstance(db, sqlite3.Connection):
            db.execute("CREATE SCHEMA IF NOT EXISTS marketlens_nse")
        for path in sorted((ROOT / "migrations").glob("*.sql")):
            for statement in path.read_text().split(";"):
                if statement.strip():
                    db.execute(statement)


def quota(key, seconds, limit):
    stamp = int(now().timestamp())
    expiry = stamp - stamp % seconds + seconds
    with transaction() as db:
        sql(db, "DELETE FROM quotas WHERE expires <= ?", stamp)
        row = sql(
            db,
            """INSERT INTO quotas VALUES (?,?,1)
            ON CONFLICT(bucket) DO UPDATE SET calls=quotas.calls+1
            WHERE quotas.calls < ? RETURNING calls""",
            f"{key}:{expiry}",
            expiry,
            limit,
        ).fetchone()
        return row is not None
