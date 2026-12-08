"""Download Binance's free public data and keep it in a local Parquet store.

Two daily datasets from data.binance.vision (USD-M futures) are used:

* ``aggTrades``: every trade with its aggressor side.
* ``bookDepth``: total resting size within fixed percentage bands around
  the mid price, snapshotted about every 30 seconds.

Historical best bid/ask and full order-book history are not in the free
archive; the backtest reconstructs quotes from trades instead.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data/futures/um/daily"


# ---- parsing ---------------------------------------------------------------


def to_millis(ts: np.ndarray) -> np.ndarray:
    """Epoch timestamps in ms. Newer archive files use microseconds."""
    ts = np.asarray(ts, dtype=np.int64)
    return ts // 1000 if ts.size and ts.max() > 10**14 else ts


def parse_agg_trades(raw: bytes) -> pd.DataFrame:
    """aggTrades CSV -> columns ts (ms), price, qty, buyer_maker, agg_id, sorted by time.

    ``buyer_maker`` is True when the seller was the aggressor. Older files have
    no header row and some use microsecond timestamps; both are handled.
    """
    has_header = raw[:1].isalpha()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None).iloc[:, :7]
    df.columns = ["agg_id", "price", "qty", "first_id", "last_id", "ts", "buyer_maker"]
    buyer_maker = df["buyer_maker"]
    if buyer_maker.dtype != bool:
        buyer_maker = buyer_maker.astype(str).str.lower().map({"true": True, "false": False})
        if buyer_maker.isna().any():
            raise ValueError("unparseable buyer_maker flag")
    out = pd.DataFrame(
        {
            "ts": to_millis(df["ts"].to_numpy()),
            "price": df["price"].to_numpy(dtype=np.float64),
            "qty": df["qty"].to_numpy(dtype=np.float64),
            "buyer_maker": buyer_maker.to_numpy(dtype=bool),
            "agg_id": df["agg_id"].to_numpy(dtype=np.int64),
        }
    )
    return out.sort_values(["ts", "agg_id"], kind="stable").reset_index(drop=True)


def parse_book_depth(raw: bytes) -> pd.DataFrame:
    """bookDepth CSV -> columns ts (ms), pct, depth, notional."""
    df = pd.read_csv(io.BytesIO(raw))
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ms").astype("int64").to_numpy(),
            "pct": df["percentage"].to_numpy(dtype=np.float64),
            "depth": df["depth"].to_numpy(dtype=np.float64),
            "notional": df["notional"].to_numpy(dtype=np.float64),
        }
    )


PARSERS = {"aggTrades": parse_agg_trades, "bookDepth": parse_book_depth}


# ---- downloading -----------------------------------------------------------


class ChecksumError(RuntimeError):
    pass


def url(kind: str, symbol: str, day: dt.date) -> str:
    return f"{BASE_URL}/{kind}/{symbol}/{symbol}-{kind}-{day.isoformat()}.zip"


def http_get(address: str, retries: int = 3) -> bytes | None:
    """GET with retries. Returns None when the file does not exist (404)."""
    for attempt in range(retries):
        try:
            r = requests.get(address, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    return None


def download(kind: str, symbol: str, day: dt.date, get=http_get) -> pd.DataFrame | None:
    """Download, checksum-verify and parse one day. None if the archive has no file for it."""
    address = url(kind, symbol, day)
    blob = get(address)
    if blob is None:
        return None
    expected = get(address + ".CHECKSUM")
    if expected is not None and hashlib.sha256(blob).hexdigest() != expected.decode().split()[0]:
        raise ChecksumError(f"sha256 mismatch for {address}")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        return PARSERS[kind](zf.read(zf.namelist()[0]))


def date_range(start: dt.date, end: dt.date) -> list[dt.date]:
    """Every day from start to end, inclusive."""
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


# ---- local store -----------------------------------------------------------


class TickStore:
    """One Parquet file per dataset, symbol and day: ``<root>/<kind>/<symbol>/<date>.parquet``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, kind: str, symbol: str, day: dt.date) -> Path:
        return self.root / kind / symbol / f"{day.isoformat()}.parquet"

    def write(self, df: pd.DataFrame, kind: str, symbol: str, day: dt.date) -> None:
        p = self.path(kind, symbol, day)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(p)  # a crashed download never leaves a half-written file

    def ingest(self, kind: str, symbol: str, start: dt.date, end: dt.date, fetch=download) -> dict[str, int]:
        """Download the days that are not stored yet. Returns counts written / skipped / missing."""
        counts = {"written": 0, "skipped": 0, "missing": 0}
        for day in date_range(start, end):
            if self.path(kind, symbol, day).exists():
                counts["skipped"] += 1
                continue
            df = fetch(kind, symbol, day)
            if df is None:
                counts["missing"] += 1
                continue
            self.write(df, kind, symbol, day)
            counts["written"] += 1
        return counts

    def read(self, kind: str, symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
        """All stored days from start to end, in time order."""
        files = [p for d in date_range(start, end) if (p := self.path(kind, symbol, d)).exists()]
        if not files:
            raise FileNotFoundError(f"no {kind} data for {symbol} between {start} and {end}")
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
