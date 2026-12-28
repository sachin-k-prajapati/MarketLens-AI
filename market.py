"""Market providers and causal indicators. Prices use INR throughout."""

from datetime import date, timedelta, datetime, time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

ROOT = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")
STOCKS = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "HDFCBANK": "HDFC Bank",
    "INFY": "Infosys",
    "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India",
    "ITC": "ITC",
    "BHARTIARTL": "Bharti Airtel",
    "BAJFINANCE": "Bajaj Finance",
    "AXISBANK": "Axis Bank",
    "HCLTECH": "HCL Technologies",
    "HINDUNILVR": "Hindustan Unilever",
    "KOTAKBANK": "Kotak Mahindra Bank",
    "M&MFIN": "Mahindra & Mahindra Financial Services",
    "MARUTI": "Maruti Suzuki India",
    "NTPC": "NTPC",
    "SUNPHARMA": "Sun Pharmaceutical Industries",
    "ULTRACEMCO": "UltraTech Cement",
}
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
FEATURES = [
    "Close",
    "SMA_50",
    "SMA_26",
    "SMA_12",
    "RSI",
    "STOCH",
    "MACD_SIGNAL",
    "ATR",
    "BB_UPPER",
    "BB_LOWER",
    "OBV",
    "HIGH_252",
    "LOW_252",
    "Price_Change",
    "Price_Change_Direction",
]
WINDOW = 60
START = date(2021, 1, 4)
TRAIN_END = date(2025, 12, 31)
HORIZONS = (1, 5)


def validate(frame, sessions):
    if not isinstance(frame.index, pd.DatetimeIndex) or not set(COLUMNS) <= set(
        frame.columns
    ):
        raise ValueError("Missing dates or OHLCV columns")
    bars = frame[COLUMNS].copy()
    if bars.index.tz:
        bars.index = bars.index.tz_convert("Asia/Kolkata").tz_localize(None)
    bars.index = bars.index.normalize()
    bars = bars.sort_index().apply(pd.to_numeric, errors="raise")
    if bars.empty or bars.index.has_duplicates or not np.isfinite(bars).all().all():
        raise ValueError("Empty, duplicate or incomplete observations")
    if not bars.index.equals(sessions):
        raise ValueError("Missing or unexpected trading sessions")
    if (
        (bars.iloc[:, :4] <= 0).any().any()
        or (bars.Volume < 0).any()
        or (bars.Volume % 1 != 0).any()
        or (bars.High < bars[["Open", "Close", "Low"]].max(axis=1)).any()
        or (bars.Low > bars[["Open", "Close"]].min(axis=1)).any()
    ):
        raise ValueError("Inconsistent OHLCV values")
    return bars.round(2)


class Demo:
    name = "Synthetic · weekday sessions"
    basis = "Simulated INR · no corporate actions"

    def sessions(self, start, end):
        return pd.bdate_range(start, end)

    def fetch(self, symbol, start, end):
        # Independent streams keep the historical prefix stable when the range grows.
        dates = self.sessions(START, end)
        seed = list(STOCKS).index(symbol) + 101
        random = np.random.default_rng(seed)
        noise = random.standard_normal((len(dates), 5))
        trend = 0.00015 + 0.001 * np.sin(np.arange(len(dates)) / 32 + seed)
        close = (400 + 95 * (seed - 100)) * np.exp(
            np.cumsum(trend + 0.013 * noise[:, 0])
        )
        opening = np.r_[close[0], close[:-1]] * np.exp(0.004 * noise[:, 1])
        high = np.maximum(close, opening) * np.exp(0.006 * abs(noise[:, 2]))
        low = np.minimum(close, opening) * np.exp(-0.006 * abs(noise[:, 3]))
        volume = np.rint(2e6 * np.exp(0.5 * noise[:, 4]))
        bars = pd.DataFrame(
            dict(zip(COLUMNS, (opening, high, low, close, volume))), index=dates
        )
        return validate(bars.loc[str(start) :], self.sessions(start, end))


# NSE capital-market circulars CMTR/71775, 72260, 76941 and 78111.
# Special sessions can occur on weekends. Fail closed beyond the calendar.
HOLIDAYS = pd.to_datetime(
    """
2026-01-15 2026-01-26 2026-03-03 2026-03-26 2026-03-31 2026-04-03
2026-04-14 2026-05-01 2026-05-28 2026-06-26 2026-09-14 2026-10-02
2026-10-20 2026-11-10 2026-11-24 2026-12-25
2027-01-26 2027-03-10 2027-03-22 2027-03-26 2027-04-14 2027-04-15
2027-04-19 2027-05-17 2027-06-16
""".split()
)


class PersonalYahoo:
    name = "Yahoo Finance · NSE · adjusted daily OHLC"
    basis = "INR · adjusted OHLC · reported volume"

    def __init__(self, calendar=None):
        if calendar:
            self.days = pd.DatetimeIndex(Path(calendar).read_text().splitlines())
        else:
            weekdays = pd.bdate_range("2025-12-29", "2027-12-31").difference(HOLIDAYS)
            self.days = weekdays.union(pd.DatetimeIndex(["2026-11-08"]))
        if not self.days.is_unique or not self.days.is_monotonic_increasing:
            raise ValueError("Invalid session calendar")

    def sessions(self, start, end):
        if start < self.days[0].date() or end > self.days[-1].date():
            raise ValueError("Calendar does not cover date range")
        return self.days[(self.days.date >= start) & (self.days.date <= end)]

    def latest_completed(self, stamp):
        local = stamp.astimezone(IST)
        end = local.date() - timedelta(days=local.time() < clock(17))
        return self.sessions(self.days[0].date(), end)[-1].date()

    def next_session(self, cutoff):
        future = self.days[self.days.date > cutoff]
        if not len(future):
            raise ValueError("No verified future trading session")
        return future[0].date()

    def fetch(self, symbol, stamp):
        import yfinance as yf

        if symbol not in STOCKS:
            raise ValueError("Unsupported symbol")
        ticker = yf.Ticker(symbol + ".NS")
        raw = ticker.history(
            period="1y", auto_adjust=True, keepna=True, timeout=15, raise_errors=True
        )
        meta = ticker.history_metadata
        if (
            meta.get("symbol") != symbol + ".NS"
            or meta.get("fullExchangeName") != "NSE"
            or meta.get("currency") != "INR"
            or meta.get("exchangeTimezoneName") != "Asia/Kolkata"
            or not meta.get("longName")
        ):
            raise ValueError("Unexpected instrument metadata")
        if raw.empty or not isinstance(raw.index, pd.DatetimeIndex) or not raw.index.tz:
            raise ValueError("No timezone-aware daily bars")
        raw.index = raw.index.tz_convert(IST).tz_localize(None).normalize()
        if raw.index.has_duplicates:
            raise ValueError("Duplicate sessions")
        expected = self.latest_completed(stamp)
        sessions = self.sessions(raw.index.min().date(), expected)
        # Exclude partial, zero-volume and non-session rows, and report gaps.
        eligible = raw.loc[raw.index.isin(sessions), COLUMNS].dropna()
        eligible = eligible[eligible.Volume > 0]
        missing = sessions.difference(eligible.index)
        bars = validate(eligible, eligible.index.sort_values())
        if len(bars) < 112:
            raise ValueError("Insufficient verified observations")
        return bars, dict(
            name=meta["longName"],
            ticker=meta["symbol"],
            exchange="NSE",
            currency="INR",
            market_time=datetime.fromtimestamp(
                meta["regularMarketTime"], IST
            ).isoformat(),
            missing=missing.strftime("%Y-%m-%d").tolist(),
        )


def indicators(bars):
    df = bars.copy()
    close = df.Close
    for n in (12, 26, 50):
        df[f"SMA_{n}"] = close.rolling(n).mean()
    df["RSI"] = RSIIndicator(close).rsi()
    df["STOCH"] = StochasticOscillator(df.High, df.Low, close).stoch()
    macd = MACD(close)
    df["MACD"], df["MACD_SIGNAL"] = macd.macd(), macd.macd_signal()
    bb = BollingerBands(close)
    df["BB_UPPER"], df["BB_MIDDLE"], df["BB_LOWER"] = (
        bb.bollinger_hband(),
        bb.bollinger_mavg(),
        bb.bollinger_lband(),
    )
    df["ATR"] = AverageTrueRange(df.High, df.Low, close).average_true_range()
    df["OBV"] = OnBalanceVolumeIndicator(close, df.Volume).on_balance_volume()
    df["HIGH_252"], df["LOW_252"] = (
        df.High.rolling(252).max(),
        df.Low.rolling(252).min(),
    )
    df["Price_Change"] = close.pct_change(fill_method=None)
    df["Price_Change_Direction"] = (df.Price_Change > 0).astype(int)
    return df


def risk(close):
    returns = np.log(close).diff()
    return dict(
        change=100 * (close.iloc[-1] / close.iloc[0] - 1),
        volatility=100 * returns.std() * np.sqrt(252),
        drawdown=100 * (close / close.cummax() - 1).min(),
    )
