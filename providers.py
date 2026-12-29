"""Market data adapters. Authenticated personal data never enters the public feed."""

import os
from datetime import timedelta
from typing import Protocol
from urllib.parse import quote

import pandas as pd
import requests

from market import COLUMNS, IST, STOCKS, PersonalYahoo, validate, NSECalendar


class DailyProvider(Protocol):
    name: str
    basis: str

    def fetch(self, symbol, stamp) -> tuple[pd.DataFrame, dict]: ...


ISIN = {
    "AXISBANK": "INE238A01034",
    "BAJFINANCE": "INE296A01032",
    "BHARTIARTL": "INE397D01024",
    "HCLTECH": "INE860A01027",
    "HDFCBANK": "INE040A01034",
    "HINDUNILVR": "INE030A01027",
    "ICICIBANK": "INE090A01021",
    "ITC": "INE154A01025",
    "INFY": "INE009A01021",
    "KOTAKBANK": "INE237A01036",
    "M&MFIN": "INE774D01024",
    "MARUTI": "INE585B01010",
    "NTPC": "INE733E01010",
    "RELIANCE": "INE002A01018",
    "SBIN": "INE062A01020",
    "SUNPHARMA": "INE044A01036",
    "TCS": "INE467B01029",
    "ULTRACEMCO": "INE481G01011",
}


class Upstox(NSECalendar):
    name = "Upstox · NSE daily"
    basis = "INR · provider OHLC · reported volume"

    def fetch(self, symbol, stamp):
        if os.getenv("PRODUCTION") == "1":
            raise RuntimeError("Private research only")
        instrument = quote("NSE_EQ|" + ISIN[symbol], safe="")
        end = self.latest_completed(stamp)
        start = max(self.days[0].date(), end - timedelta(days=364))
        response = requests.get(
            f"https://api.upstox.com/v3/historical-candle/{instrument}/days/1/{end}/{start}",
            headers={
                "Authorization": "Bearer " + os.environ["UPSTOX_ANALYTICS_TOKEN"],
                "Accept": "application/json",
            },
            timeout=(4, 15),
            allow_redirects=False,
        )
        response.raise_for_status()
        body = response.json()
        if body["status"] != "success":
            raise ValueError("Upstox history unavailable")
        candles = body["data"]["candles"]
        dates = (
            pd.DatetimeIndex([c[0] for c in candles])
            .tz_convert(IST)
            .tz_localize(None)
            .normalize()
        )
        raw = pd.DataFrame([c[1:6] for c in candles], index=dates, columns=COLUMNS)
        sessions = self.sessions(start, end)
        raw = raw.loc[raw.index.isin(sessions) & (raw.Volume > 0)].dropna()
        bars = validate(raw, raw.index.sort_values())
        if len(bars) < 112:
            raise ValueError("Too few observed sessions")
        return bars, dict(
            name=STOCKS[symbol],
            ticker=symbol + ".NS",
            exchange="NSE",
            currency="INR",
            market_time=str(bars.index[-1].date()),
            missing=sessions.difference(bars.index).strftime("%Y-%m-%d").tolist(),
        )


def private_provider():
    cls = {"yfinance": PersonalYahoo, "upstox": Upstox}[
        os.getenv("PRIVATE_PROVIDER", "yfinance")
    ]
    return cls(os.getenv("NSE_CALENDAR"))


def eligible(stamp):
    return NSECalendar(os.getenv("NSE_CALENDAR")).latest_completed(
        stamp - timedelta(days=30)
    )


class DelayedNSE(NSECalendar):
    name = "Nifty 500 daily OHLCV · Kaggle"
    basis = "INR · provider OHLC · 30-day lag"

    def __init__(self, records):
        super().__init__(os.getenv("NSE_CALENDAR"))
        self.records = records

    def fetch(self, symbol, stamp):
        from archive import END

        if (
            symbol not in STOCKS
            or not isinstance(self.records, list)
            or len(self.records) > 16
            or any(
                not isinstance(r, list)
                or len(r) != 6
                or not isinstance(r[0], str)
                or any(type(x) not in (int, float) for x in r[1:])
                for r in self.records
            )
        ):
            raise ValueError("Invalid daily batch")
        end = eligible(stamp)
        dates = pd.to_datetime([r[0] for r in self.records], format="%Y-%m-%d")
        if dates.tz or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("Invalid session order")
        sessions = self.sessions(pd.Timestamp(END).date(), end)
        if any(d not in sessions or d <= pd.Timestamp(END) for d in dates):
            raise ValueError("Out-of-window session")
        raw = pd.DataFrame([r[1:] for r in self.records], index=dates, columns=COLUMNS)
        if raw.empty:
            return raw, {}
        if (
            (raw.Volume <= 0).any()
            or (raw.Volume > 10**11).any()
            or (raw.Close > 10**7).any()
        ):
            raise ValueError("Invalid daily observation")
        return validate(raw, dates), dict(source=self.name)
