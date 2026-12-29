"""StockIQ v3 research sample. Only verified historical bars enter the public app."""

from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import sha256

import pandas as pd

from market import ROOT, IST, STOCKS, validate, PersonalYahoo

END = "2026-11-27"
SOURCE = "StockIQ v3 · NSE daily archive"
DIGEST = "fb9ed56af25324cd5f89be2484874788afc58f5ae12acd86fd31cadc9c730dfa"
FILE = ROOT / "artifacts/nse.csv.gz"


@lru_cache(maxsize=1)
def histories():
    if sha256(FILE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Archive checksum mismatch")
    raw = pd.read_csv(FILE, parse_dates=["Date"], index_col="Date")
    days = raw.index.unique()
    if days[-1] != pd.Timestamp(END) or days[-1].date() >= datetime.now(
        IST
    ).date() - timedelta(days=30):
        raise ValueError("Archive date outside research window")
    if set(raw.Symbol) != set(STOCKS) or (raw.Volume <= 0).any():
        raise ValueError("Invalid instrument or volume")
    calendar = PersonalYahoo().days
    expected = calendar[
        (calendar <= days[-1]) & (calendar != pd.Timestamp("2026-11-08"))
    ]
    if not days[days >= calendar[0]].equals(expected):
        raise ValueError("Unexpected calendar gap")
    return {symbol: validate(raw.loc[raw.Symbol == symbol], days) for symbol in STOCKS}
