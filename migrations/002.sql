CREATE TABLE IF NOT EXISTS private_feed (
    symbol TEXT PRIMARY KEY REFERENCES stocks(symbol),
    first_session DATE NOT NULL,
    refreshed TIMESTAMPTZ NOT NULL,
    metadata TEXT NOT NULL
);
