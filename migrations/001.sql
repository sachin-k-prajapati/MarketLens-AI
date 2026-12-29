CREATE TABLE IF NOT EXISTS stocks (
    symbol TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT REFERENCES stocks(symbol), session DATE NOT NULL,
    open NUMERIC(16,2) NOT NULL, high NUMERIC(16,2) NOT NULL,
    low NUMERIC(16,2) NOT NULL, close NUMERIC(16,2) NOT NULL, volume BIGINT NOT NULL,
    CHECK (low > 0 AND low <= open AND low <= close AND high >= open AND high >= close AND volume >= 0),
    PRIMARY KEY (symbol, session)
);
CREATE TABLE IF NOT EXISTS refreshes (
    symbol TEXT REFERENCES stocks(symbol), refreshed TIMESTAMPTZ NOT NULL,
    cutoff DATE NOT NULL, PRIMARY KEY (symbol, refreshed)
);
CREATE TABLE IF NOT EXISTS model_versions (
    version TEXT PRIMARY KEY, horizon INTEGER NOT NULL CHECK (horizon IN (1,5)),
    metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    symbol TEXT REFERENCES stocks(symbol), version TEXT REFERENCES model_versions(version),
    cutoff DATE NOT NULL, generated TIMESTAMPTZ NOT NULL, results TEXT NOT NULL,
    PRIMARY KEY (symbol, version, cutoff)
);
CREATE TABLE IF NOT EXISTS quotas (
    bucket TEXT PRIMARY KEY, expires BIGINT NOT NULL, calls INTEGER NOT NULL
);
