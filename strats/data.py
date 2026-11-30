"""Daily closes, total-return adjusted or official, cached as Parquet, checked at the boundary."""

import os
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError

MAX_DAILY_MOVE = 0.40
# Symbols whose real moves can break MAX_DAILY_MOVE. Worst days on Yahoo through 2026-11: ^VIX
# +116% and ^VIX3M +65% (2018-02-05), VIXY +43% (2024-08-05). The futures index under VIXY and
# SVIX rose ~96% at its 4:15 settle on 2018-02-05, taking XIV, a -1x note, down ~96%. So for
# them the check flags only a move over 100%: a fall to zero is caught as price <= 0, and an
# unadjusted reverse split still shows.
DAILY_MOVE_LIMITS = {"^VIX": 1.5, "^VIX3M": 1.0, "VIXY": 1.0, "SVIX": 1.0}
# symbol -> (base, beta): before the symbol's first real close its daily return is beta times the
# base's, chained so the series joins the first real close. SVIX (-1x short-term VIX futures)
# lists 2022-03-30; VIXY (1x the same futures) has traded since 2011.
SPLICES: dict[str, tuple[str, float]] = {"SVIX": ("VIXY", -1.0)}
EARLIEST = "1970-01-01"  # start for an open-ended load; sources return from listing


class DataIntegrityError(ValueError):
    """Prices failed a check that every backtest relies on."""


def _yfinance(symbol: str, start: date, end: date, adjust: bool = True) -> pd.Series:
    """Yahoo closes adjusted for splits and dividends, `end` inclusive. With adjust False, the
    official close, adjusted for splits only: the price a fill at that close saw.

    Yahoo publishes no rate limit. It answers bursts with HTTP 429, so fetch one
    symbol per call and let the cache absorb repeat loads.
    """
    try:
        hist = yf.Ticker(symbol).history(
            start=start, end=end + timedelta(days=1), auto_adjust=adjust, raise_errors=True
        )
    except YFPricesMissingError:  # no bars in the range, e.g. before the symbol listed
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    close = hist["Close"]
    close.index = close.index.tz_localize(None).normalize()
    return close


# source name -> fetch(symbol, start, end) returning closes on a DatetimeIndex. Backtests use
# adjusted closes. A fill is priced against the official close: an adjusted close sits below it by
# every later dividend, about 34 bps for IEF a month on.
SOURCES: dict[str, Callable[[str, date, date], pd.Series]] = {
    "yfinance": _yfinance,
    "yfinance-close": partial(_yfinance, adjust=False),
}


def load(
    symbols: Iterable[str],
    start: date | str | None,
    end: date | str | None,
    source: str = "yfinance",
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Adjusted closes, trading days x symbols, from `start` to `end` inclusive.

    `None` means no limit. Today's bar may be a live quote, so loads end at
    yesterday's close at the latest.
    """
    yesterday = _today() - pd.Timedelta(days=1)
    start = pd.Timestamp(start or EARLIEST)
    end = yesterday if end is None else min(pd.Timestamp(end), yesterday)
    if start > end:
        raise DataIntegrityError(f"empty range {start:%F}..{end:%F} (loads end at yesterday)")
    root = Path(cache_dir or os.environ.get("STRATS_DATA_DIR", "data")) / source
    columns, fresh = {}, {}
    for symbol in symbols:
        close, fetched = _cached(symbol, start, end, source, root)
        columns[symbol] = close.loc[start:end]
        if fetched is not None:
            fresh[symbol] = fetched
    prices = pd.DataFrame(columns)
    # Yahoo's ^VIX quotes US market holidays since 2026 (Cboe computes it then). An index ("^")
    # is not traded, so once a traded symbol has a close, keep only days something traded.
    trades = prices[[s for s in prices if not s.startswith("^")]].notna().any(axis=1)
    prices = prices[trades | ~trades.cummax()]
    if prices.empty:
        raise DataIntegrityError(f"no prices for {list(columns)} {start:%F}..{end:%F}")
    if unlisted := [s for s in prices if prices[s].isna().all()]:
        # Not a gap: the cache is fine, the range is before these symbols have any history.
        raise DataIntegrityError(f"{unlisted} have no prices in {start:%F}..{end:%F}")
    # ponytail: a missing day shows up only against the other symbols' days, so a
    # one-symbol load cannot see gaps. Add an exchange calendar when a spec needs that.
    try:
        _check(prices)
    except DataIntegrityError:
        # A gap cached by an earlier one-symbol load only shows up here. Drop this load's
        # cache so the retry refetches after the vendor repairs it.
        for symbol in columns:
            (root / f"{symbol}.parquet").unlink(missing_ok=True)
        raise
    # Cache only after the cross-symbol check, so a rejected fetch is refetched next time.
    for symbol, frame in fresh.items():
        _write(frame, root / f"{symbol}.parquet")
    return prices


def _today() -> pd.Timestamp:
    return pd.Timestamp.now("America/New_York").normalize().tz_localize(None)


def _cached(symbol: str, start: pd.Timestamp, end: pd.Timestamp, source: str, root: Path):
    """Closes covering start..end, plus the frame to cache when they were fetched."""
    path = root / f"{symbol}.parquet"
    lo, hi = start, end
    if path.exists():
        cached = pd.read_parquet(path)
        lo0, hi0 = pd.Timestamp(cached.attrs["start"]), pd.Timestamp(cached.attrs["end"])
        if lo0 <= start and end <= hi0:
            return cached["close"], None
        lo, hi = min(lo, lo0), max(hi, hi0)

    close = _fetch(source, symbol, lo.date(), hi.date())
    close.index = pd.DatetimeIndex(close.index).as_unit("us")  # pandas 3 default; Parquet has no "s"
    close = close[close.index <= hi]
    if close.empty:
        raise DataIntegrityError(f"{source} returned no prices for {symbol} {lo:%F}..{hi:%F}")
    _check(close.to_frame(symbol))

    frame = close.rename("close").to_frame()
    frame.attrs = {"start": lo.isoformat(), "end": hi.isoformat()}
    return close, frame


def _fetch(source: str, symbol: str, start: date, end: date) -> pd.Series:
    """The source's closes, with a SPLICES symbol extended back by its synthetic history."""
    fetch = SOURCES[source]
    if symbol not in SPLICES:
        return fetch(symbol, start, end)
    base, beta = SPLICES[symbol]
    # Through yesterday, so the first real close the splice joins is there even when `end` is
    # before the listing. _cached trims the tail back to `end`.
    real = fetch(symbol, start, (_today() - pd.Timedelta(days=1)).date())
    if real.empty:
        return real
    first = real.index[0]
    base_close = fetch(base, start, first.date())
    _check(base_close.to_frame(base))  # a gap or NaN in the base must not become flat prices
    growth = 1 + beta * base_close.pct_change()
    growth.iloc[0] = 1.0  # only the first bar has no return
    chain = growth.cumprod()
    if first not in chain.index:
        raise DataIntegrityError(f"{base} has no close on {first:%F} to splice {symbol} onto")
    synthetic = real.iloc[0] * chain / chain[first]
    return pd.concat([synthetic[synthetic.index < first], real])


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, path)


def _check(prices: pd.DataFrame) -> None:
    if not (prices.index.is_unique and prices.index.is_monotonic_increasing):
        raise DataIntegrityError(f"dates are duplicated or out of order for {list(prices)}")
    for symbol, col in prices.items():
        live = col.loc[col.first_valid_index() :]
        if live.isna().any():
            raise DataIntegrityError(f"{symbol}: no price on {_dates(live.isna())}")
        if (live <= 0).any():
            raise DataIntegrityError(f"{symbol}: price <= 0 on {_dates(live <= 0)}")
        limit = DAILY_MOVE_LIMITS.get(symbol, MAX_DAILY_MOVE)
        moves = (live / live.shift() - 1).abs() > limit
        if moves.any():
            raise DataIntegrityError(f"{symbol}: one-day move over {limit:.0%} on {_dates(moves)}")


def _dates(mask: pd.Series) -> str:
    return ", ".join(f"{d:%F}" for d in mask.index[mask][:5])
