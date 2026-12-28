from datetime import date, datetime, timezone
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

import app
import jobs
import store
from legacy import feature_frame, load_model, replay
from market import PersonalYahoo

STAMP = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)


@pytest.fixture
def feed(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_MODE", "personal")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("PRODUCTION", raising=False)
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(store, "now", lambda: STAMP)
    monkeypatch.setattr(jobs, "now", lambda: STAMP)
    monkeypatch.setattr(app, "now", lambda: STAMP)
    (tmp_path / "migrations").mkdir()
    for path in (jobs.ARTIFACT.parent.parent / "migrations").glob("*.sql"):
        (tmp_path / "migrations" / path.name).write_bytes(path.read_bytes())
    store.migrate()
    dates = PersonalYahoo().sessions(date(2026, 1, 1), date(2026, 12, 28))
    prices = np.linspace(1700, 1900, len(dates))
    raw = pd.DataFrame(
        {
            "Open": prices,
            "Close": prices,
            "High": prices + 5,
            "Low": prices - 5,
            "Volume": 1000,
        },
        index=dates.tz_localize("Asia/Kolkata"),
    )
    meta = dict(
        symbol="TCS.NS",
        fullExchangeName="NSE",
        currency="INR",
        longName="Tata Consultancy Services Limited",
        exchangeTimezoneName="Asia/Kolkata",
        regularMarketTime=int(STAMP.timestamp()),
    )

    def history(**kwargs):
        assert kwargs["auto_adjust"] is True and kwargs["period"] == "1y"
        return raw.copy()

    ticker = SimpleNamespace(history=history, history_metadata=meta)
    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(Ticker=lambda symbol: ticker)
    )
    return raw, meta


@pytest.mark.parametrize(
    "key,value",
    [("currency", "USD"), ("symbol", "TCS.BO"), ("fullExchangeName", "BSE")],
)
def test_instrument_validation(feed, key, value):
    _, meta = feed
    meta[key] = value
    with pytest.raises(ValueError, match="instrument"):
        PersonalYahoo().fetch("TCS", STAMP)


def test_missing_close_and_holiday(feed):
    raw, _ = feed
    raw.loc[pd.Timestamp("2026-01-15", tz="Asia/Kolkata")] = raw.iloc[0]
    raw.loc["2026-12-28", "Close"] = np.nan
    jobs.refresh_personal("TCS", PersonalYahoo())
    response = app.app.test_client().get("/api/dashboard?symbol=TCS")
    assert response.status_code == 200
    assert b"NaN" not in response.data
    data = response.json
    assert data["stock"]["stale"] and data["stock"]["missing"] == ["2026-12-28"]
    assert data["stock"]["latest"]["session"] == "2026-12-24"
    assert data["model"]["forecast"] is None
    assert len(data["model"]["history"]) == 7
    assert (
        app.app.test_client()
        .post("/api/research", json={"question": "forecast"})
        .status_code
        == 503
    )
    assert app.app.test_client().get("/api/dashboard?symbol=INFY").status_code == 503


def test_original_model_and_dates(feed):
    bars, _ = PersonalYahoo().fetch("TCS", STAMP)
    model, features, target = load_model("TCS")
    inputs = feature_frame(bars)
    assert inputs.shape == (67, 15)
    prefix = feature_frame(bars.iloc[:-1])
    np.testing.assert_allclose(prefix.tail(60), inputs.iloc[-61:-1])
    prediction = model(
        features.transform(prefix.tail(60).to_numpy())[None, :, :], training=False
    ).numpy()
    original = target.inverse_transform(prediction).item()
    result = replay("TCS", bars, PersonalYahoo(), STAMP, False)
    assert result["forecast"]["target"] == "2026-12-29"
    assert result["history"][-1]["point"] == pytest.approx(original, abs=0.01)
    assert result["history"][-1]["actual"] == bars.Close.iloc[-1]
    at_open = datetime(2026, 12, 29, 3, 45, tzinfo=timezone.utc)
    assert replay("TCS", bars, PersonalYahoo(), at_open, False)["forecast"] is None


def test_private_database_guard(feed, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid")
    with pytest.raises(RuntimeError, match="separate"):
        store.connection()
    monkeypatch.setenv("PRODUCTION", "1")
    with pytest.raises(RuntimeError, match="local only"):
        store.connection()
