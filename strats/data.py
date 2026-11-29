"""Total-return adjusted daily closes, cached as Parquet, checked at the boundary."""

import os
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

MAX_DAILY_MOVE = 0.40


class DataIntegrityError(ValueError):
    """Prices failed a check that every backtest relies on."""


def _yfinance(symbol: str, start: date, end: date) -> pd.Series:
    """Yahoo closes adjusted for splits and dividends, `end` inclusive.

    Yahoo publishes no rate limit. It answers bursts with HTTP 429, so fetch one
    symbol per call and let the cache absorb repeat loads.
    """
    hist = yf.Ticker(symbol).history(
        start=start, end=end + timedelta(days=1), auto_adjust=True, raise_errors=True
    )
    close = hist["Close"]
    close.index = close.index.tz_localize(None).normalize()
    return close


# source name -> fetch(symbol, start, end) returning adjusted closes on a DatetimeIndex
SOURCES: dict[str, Callable[[str, date, date], pd.Series]] = {"yfinance": _yfinance}


def load(
    symbols: Iterable[str],
    start: date | str,
    end: date | str,
    source: str = "yfinance",
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Adjusted closes, trading days x symbols, from `start` to `end` inclusive."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    root = Path(cache_dir or os.environ.get("STRATS_DATA_DIR", "data")) / source
    prices = pd.DataFrame({s: _cached(s, start, end, source, root) for s in symbols})
    # ponytail: a missing day shows up only against the other symbols' days, so a
    # one-symbol load cannot see gaps. Add an exchange calendar when a spec needs that.
    _check(prices)
    return prices


def _cached(symbol: str, start: pd.Timestamp, end: pd.Timestamp, source: str, root: Path):
    # ponytail: today's bar may be a live quote, so it is never fetched or cached.
    # Today's close appears from tomorrow on.
    today = pd.Timestamp.now("America/New_York").normalize().tz_localize(None)
    end = min(end, today)
    path = root / f"{symbol}.parquet"
    lo, hi = start, end
    if path.exists():
        cached = pd.read_parquet(path)
        lo0, hi0 = pd.Timestamp(cached.attrs["start"]), pd.Timestamp(cached.attrs["end"])
        if lo0 <= start and end <= hi0:
            return cached["close"].loc[start:end]
        lo, hi = min(lo, lo0), max(hi, hi0)

    close = SOURCES[source](symbol, lo.date(), hi.date())
    close.index = pd.DatetimeIndex(close.index).as_unit("us")  # pandas 3 default; Parquet has no "s"
    close = close[close.index < today]
    if close.empty:
        raise DataIntegrityError(f"{source} returned no prices for {symbol} {lo:%F}..{hi:%F}")
    _check(close.to_frame(symbol))

    frame = close.rename("close").to_frame()
    frame.attrs = {"start": lo.isoformat(), "end": hi.isoformat()}
    root.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, path)
    return frame["close"].loc[start:end]


def _check(prices: pd.DataFrame) -> None:
    for symbol, col in prices.items():
        live = col.loc[col.first_valid_index() :]
        if live.isna().any():
            raise DataIntegrityError(f"{symbol}: no price on {_dates(live.isna())}")
        if (live <= 0).any():
            raise DataIntegrityError(f"{symbol}: price <= 0 on {_dates(live <= 0)}")
        moves = (live / live.shift() - 1).abs() > MAX_DAILY_MOVE
        if moves.any():
            raise DataIntegrityError(
                f"{symbol}: one-day move over {MAX_DAILY_MOVE:.0%} on {_dates(moves)}"
            )


def _dates(mask: pd.Series) -> str:
    return ", ".join(f"{d:%F}" for d in mask.index[mask][:5])
