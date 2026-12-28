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
CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY, symbol TEXT NOT NULL, model TEXT NOT NULL,
    version TEXT NOT NULL, cutoff DATE NOT NULL, generated TIMESTAMPTZ NOT NULL,
    target DATE NOT NULL, horizon INTEGER NOT NULL CHECK (horizon IN (1,5)),
    origin NUMERIC(16,2) NOT NULL, point NUMERIC(16,2) NOT NULL,
    low NUMERIC(16,2), high NUMERIC(16,2),
    actual NUMERIC(16,2), resolved TIMESTAMPTZ, error NUMERIC(16,2),
    correct BOOLEAN, covered BOOLEAN,
    FOREIGN KEY (symbol,version,cutoff) REFERENCES evaluations(symbol,version,cutoff),
    UNIQUE (symbol,model,horizon,target),
    CHECK (target > cutoff AND point > 0 AND origin > 0),
    CHECK ((low IS NULL AND high IS NULL) OR (low IS NOT NULL AND high IS NOT NULL AND low <= high)),
    CHECK ((actual IS NULL AND resolved IS NULL AND error IS NULL AND correct IS NULL)
        OR (actual > 0 AND resolved >= generated AND error >= 0 AND correct IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS pending ON forecasts (symbol,target) WHERE resolved IS NULL;
CREATE INDEX IF NOT EXISTS forecast_history ON forecasts (symbol,horizon,generated);
CREATE TABLE IF NOT EXISTS quotas (
    bucket TEXT PRIMARY KEY, expires BIGINT NOT NULL, calls INTEGER NOT NULL
);
