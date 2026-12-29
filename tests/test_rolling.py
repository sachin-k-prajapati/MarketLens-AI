from datetime import datetime
import json
import pandas as pd
import pytest

import app
import jobs
import research
import store
from archive import histories
from market import IST
from providers import DelayedNSE, Upstox, eligible

BEFORE = datetime(2026, 12, 30, 16, 59, tzinfo=IST)
AFTER = datetime(2026, 12, 30, 17, 0, tzinfo=IST)
CANDLE = ["2026-11-30", 1389, 1390, 1373, 1383.4, 13388167]


def test_delay_is_enforced_at_the_server():
    assert str(eligible(BEFORE)) == "2026-11-27"
    assert str(eligible(AFTER)) == "2026-11-30"
    with pytest.raises(ValueError):
        DelayedNSE([CANDLE]).fetch("RELIANCE", BEFORE)
    for bad in ([CANDLE, CANDLE], [["2026-11-29", *CANDLE[1:]]], [[*CANDLE[:-1], 0]]):
        with pytest.raises(ValueError):
            DelayedNSE(bad).fetch("RELIANCE", AFTER)


def test_roll_forward_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_MODE", "archive")
    monkeypatch.setenv("PRODUCTION", "0")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_DB", str(tmp_path / "rolling.db"))
    store.migrate()
    monkeypatch.setattr(jobs, "now", lambda: AFTER)
    monkeypatch.setattr(app, "now", lambda: AFTER)
    app.snapshot.cache_clear()
    weights = jobs.load_artifacts()
    for symbol in ["TCS", "RELIANCE"]:
        jobs.update(symbol, weights)
    for _ in range(2):
        assert jobs.update("RELIANCE", weights, DelayedNSE([CANDLE])) == "2026-11-30"
    for h in (1, 5):
        data = app.dashboard({"symbol": "RELIANCE", "horizon": str(h)})
        assert data["stock"]["latest"]["Close"] == 1383.4
        assert not data["stock"]["stale"] and data["other"]["stale"]
        assert data["common"][-1] == "2026-11-27"
        for model in data["models"]:
            projected = model["projection"]
            assert projected["cutoff"] == "2026-11-30" and projected["actual"] is None
            assert projected["target"] == ("2026-12-01" if h == 1 else "2026-12-07")
            assert model["forecast"]["actual"] == 1383.4
    with store.transaction() as db:
        assert db.execute("select count(*) from evaluations").fetchone()[0] == 6
    later = datetime(2027, 1, 1, 17, tzinfo=IST)
    monkeypatch.setattr(jobs, "now", lambda: later)
    for day in ("2026-12-02", "2026-12-01"):
        jobs.update("RELIANCE", weights, DelayedNSE([[day, *CANDLE[1:]]]))
    with store.transaction() as db:
        assert db.execute("select count(*) from evaluations").fetchone()[0] == 6
        assert len(jobs.read_bars(db, "RELIANCE")) == len(histories()["RELIANCE"]) + 3
    app.snapshot.cache_clear()


def test_read_only_upstox(monkeypatch):
    monkeypatch.setenv("PRODUCTION", "0")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "mock")
    bars = histories()["TCS"].tail(120)

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "status": "success",
                "data": {
                    "candles": [
                        [d.tz_localize(IST).isoformat(), *r, 0]
                        for d, *r in bars.iloc[::-1].itertuples(name=None)
                    ]
                },
            }

    def get(url, **kwargs):
        assert "/historical-candle/NSE_EQ%7CINE467B01029/days/1/" in url
        assert not kwargs["allow_redirects"]
        return Reply()

    monkeypatch.setattr("requests.get", get)
    got, meta = Upstox().fetch("TCS", BEFORE)
    pd.testing.assert_frame_equal(got, bars, check_names=False)
    assert meta["ticker"] == "TCS.NS"
    monkeypatch.setenv("PRODUCTION", "1")
    with pytest.raises(RuntimeError):
        Upstox().fetch("TCS", BEFORE)


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_native_tool_validation(provider, monkeypatch):
    args = {"direction": "lower", "drivers": ["RSI", "SMA_50"]}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            if provider == "gemini":
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "report_analysis",
                                            "args": args,
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "report_analysis",
                                        "arguments": json.dumps(args),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    def post(url, **kwargs):
        assert "tools" in kwargs["json"] and not kwargs["allow_redirects"]
        return Reply()

    monkeypatch.setattr("requests.post", post)
    assert research.call_tool(provider, "test", "mock", "{}")[0] == "lower"
    args["price"] = 1000
    with pytest.raises(ValueError):
        research.call_tool(provider, "test", "mock", "{}")
