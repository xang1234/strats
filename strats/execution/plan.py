"""Order planning with no I/O: portfolio and instrument files in, signed share orders out."""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import time
from types import ModuleType

import pandas as pd

MIN_GATE = 2
LIVE_LAG = 1  # weights from yesterday's close, filled at today's close
MIN_NOTIONAL = 100.0  # smaller orders are drift noise, not rebalances
DEFAULT_CUTOFF = time(15, 45)  # America/New_York; NYSE stops MOC entry at 15:50, Arca at 15:59
# ponytail: orders are sized at yesterday's closes and fill at today's, so buys keep this share
# of NAV in cash for the overnight gap. Stress case: 100,000 all in SPY rotates to 100% IEF while
# SPY falls 8% and IEF rises 4% by the close. The sale raises 92,000 and the buy costs 104,000,
# 13% short of the proceeds; with this buffer it costs 101,920, 11% short. A gap beyond the buffer
# still leaves cash negative until the next rebalance, which a margin account borrows and a cash
# account rejects at the close. Size buys from live quotes if that bites.
CASH_BUFFER = 0.02


class Refused(Exception):
    """The run is not safe to make or the config is invalid. No order was placed."""


@dataclass(frozen=True)
class Sleeve:
    id: str
    share: float  # fraction of NAV; a portfolio's shares sum to at most 1 and the rest is cash


@dataclass(frozen=True)
class Instrument:
    symbol: str  # the data layer's symbol, also the IBKR symbol
    primary_exchange: str
    sec_type: str = "STK"
    exchange: str = "SMART"
    currency: str = "USD"
    moc_cutoff: time = DEFAULT_CUTOFF  # America/New_York


@dataclass(frozen=True)
class Order:
    symbol: str
    quantity: int  # signed shares: positive buys, negative sells


@dataclass(frozen=True)
class Target:
    weights: pd.Series  # symbol -> fraction of NAV to hold after today's close
    fills_today: bool  # some sleeve's latest weights row fills at today's close
    universe: frozenset[str]  # every symbol an eligible sleeve may hold
    as_of: pd.Timestamp | None  # the earliest last close among the sleeves' data
    # Universes of sleeves with no new row today that share no symbol with another sleeve. Once
    # the account holds one, hold() keeps it as it drifted instead of resetting it to its row.
    idle: tuple[frozenset[str], ...] = ()


def sleeves(doc: Mapping) -> list[Sleeve]:
    """Parse a portfolio file: `[sleeves]` maps strategy id to share of NAV."""
    table = doc.get("sleeves")
    if not isinstance(table, Mapping):
        raise Refused("portfolio needs a [sleeves] table of strategy id = share of NAV")
    for sleeve_id, share in table.items():
        if not (isinstance(share, int | float) and not isinstance(share, bool) and 0 < share <= 1):
            raise Refused(f"sleeve {sleeve_id!r} share must be in (0, 1], got {share!r}")
    if sum(table.values()) > 1 + 1e-9:
        raise Refused(f"sleeve shares sum to {sum(table.values())}, above 1")
    # Sorted, so the blend's float sum, and every share it rounds, ignores the file's order.
    return [Sleeve(sleeve_id, float(share)) for sleeve_id, share in sorted(table.items())]


def instruments(doc: Mapping) -> dict[str, Instrument]:
    """Parse instruments.toml: one `[SYMBOL]` table per tradable symbol."""
    parsed = {}
    for symbol, table in doc.items():
        try:
            parsed[symbol] = Instrument(symbol=symbol, **table)
        except TypeError as bad:
            raise Refused(f"instrument {symbol!r}: {bad}") from bad
        if not isinstance(parsed[symbol].moc_cutoff, time):
            raise Refused(f"instrument {symbol!r}: moc_cutoff must be a TOML time like 15:45:00")
        if parsed[symbol].currency != "USD":  # NAV, cash and orders are all sized in USD
            raise Refused(f"instrument {symbol!r}: currency must be USD")
    return parsed


def eligible(
    sleeves: Iterable[Sleeve],
    registry: Mapping[str, ModuleType],
    gate_of: Callable[[ModuleType], tuple[int, ModuleType]],
) -> tuple[list[tuple[Sleeve, ModuleType]], dict[str, str]]:
    """Sleeves that may trade, each with the module gate_of checked, and the reason each other
    sleeve may not. gate_of returns a gate and the module it checked (gates.validated). Raises
    Refused when that module has another id than its sleeve: its file changed after the import."""
    kept, refused = [], {}
    for sleeve in sleeves:
        if (strategy := registry.get(sleeve.id)) is None:
            refused[sleeve.id] = "no strategy has this id"
            continue
        gate, strategy = gate_of(strategy)
        if strategy.SPEC.id != sleeve.id:
            raise Refused(f"sleeve {sleeve.id!r} reads a file that is now {strategy.SPEC.id!r}")
        if (lag := strategy.SPEC.signal_lag) != LIVE_LAG:
            refused[sleeve.id] = f"signal_lag {lag}; live trades at the close after the signal (1)"
        elif gate < MIN_GATE:
            refused[sleeve.id] = f"highest valid gate is {gate}, below {MIN_GATE}"
        else:
            kept.append((sleeve, strategy))
    return kept, refused


def target(
    books: Iterable[tuple[float, Iterable[str], pd.DataFrame, pd.DatetimeIndex, pd.DataFrame]],
    benched: Iterable[Iterable[str]] = (),
) -> Target:
    """Blend (share, universe, weights, closes, before) books into one target.

    benched holds the universes of listed sleeves that may not trade today (eligible's refusals).
    One that shares no symbol with a book is idle, so hold() keeps what the account holds of it: a
    lost gate, even from an uncommitted edit, stops a sleeve without selling it. Selling it is a
    deliberate step: take it out of the portfolio file.

    closes ends at yesterday, so today is the bar after closes[-1]. weights is the strategy's rows
    from a run on closes with today's date appended unpriced (gates.rows_known), and before the
    same for yesterday: what yesterday's run saw. A sleeve's latest row dated on or before
    closes[-1] is in force, and it fills today when it is new, dated after every row `before`
    holds. That is backtest.run's signal_lag 1 fill, and a row a strategy emits a bar late still
    fills, one day late, instead of never.
    """
    # ponytail: the account cannot tell apart sleeves that share a symbol, so such a sleeve still
    # resets to its row whenever any sleeve rebalances, and a benched one that shares a symbol
    # still sells. Keep per-sleeve books if that bites.
    books = list(books)
    blended, fills, universe, ends, quiet = pd.Series(dtype=float), False, set(), [], []
    for share, symbols, weights, closes, before in books:
        universe.update(symbols)
        ends.append(closes[-1])
        rows = weights.loc[: closes[-1]]
        if rows.empty:
            continue
        blended = blended.add(share * rows.iloc[-1].fillna(0.0), fill_value=0.0)
        seen = before.loc[: closes[-1]]
        new = seen.empty or rows.index[-1] > seen.index[-1]
        fills |= new
        if not new:
            quiet.append(frozenset(symbols))
    shared = {s for i, a in enumerate(books) for b in books[i + 1 :] for s in set(a[1]) & set(b[1])}
    traded = set().union(*(b[1] for b in books))
    idle = (
        *(u for u in quiet if not u & shared),
        *(u for u in map(frozenset, benched) if not u & traded),
    )
    # ponytail: long-only and unlevered, so the cash bound in orders() is the whole margin model.
    # Shorts need locate and borrow checks, and leverage needs buys sized from whatIf margin.
    if (blended < 0).any() or blended.sum() > 1 + 1e-9:
        raise Refused(f"blended weights {blended.round(4).to_dict()} are short or sum above 1")
    return Target(blended, fills, frozenset(universe), min(ends, default=None), idle)


def should_trade(target: Target, positions: Mapping[str, float]) -> bool:
    """True on a sleeve's fill day, or while the target asks for some of the universe, or of an
    idle sleeve's universe, and the account holds none of it. A sleeve whose row is all cash is
    deployed while it holds nothing.

    Pending orders do not count as held: a first deployment that stopped mid-batch finishes on any
    day's rerun, and orders() nets what is already pending. Never true with no eligible sleeve: an
    empty plan must not sell what the account holds. Selling a dropped portfolio is a deliberate
    kill-switch step, not a side effect of a run.
    """
    if not target.universe:
        return False
    # ponytail: a missed fill day (refused, or not run) waits for the sleeve's next row, and a
    # dropped sleeve's holdings sell at the next rebalance. Add a catch-up rule if either bites.
    return target.fills_today or any(
        any(target.weights.get(s, 0) for s in u) and not any(positions.get(s, 0) for s in u)
        for u in (target.universe, *target.idle)
    )


def hold(
    target: Target, positions: Mapping[str, float], prices: Mapping[str, float], nav: float
) -> pd.Series:
    """target.weights with each deployed idle sleeve's symbols at their held weight.

    A daily sleeve's rebalance then leaves a monthly sleeve to drift between its rows, as
    backtest.run does. An idle sleeve the account holds none of takes its row: its first deployment.
    """
    weights = target.weights.copy()
    for universe in target.idle:
        if any(positions.get(s, 0) for s in universe):
            for s in universe:  # a benched sleeve's symbols need not be in instruments.toml
                weights[s] = positions[s] * prices[s] / nav if positions.get(s) else 0.0
    return weights


def orders(
    target_weights: Mapping[str, float],
    nav: float,
    positions: Mapping[str, float],
    pending: Mapping[str, float],
    prices: Mapping[str, float],
    min_notional: float = MIN_NOTIONAL,
) -> list[Order]:
    """Signed share orders, sells first, then buys, each by symbol.

    The day's plan is the deltas from positions to target_weights * nav, rounded toward zero, with
    trades under min_notional skipped and buys scaled to the cash left after the plan's sells less
    CASH_BUFFER of nav. Positions, cash and nav hold still until the close fills, so every run in a
    day makes the same plan and orders only what pending orders lack. pending holds one direction
    per symbol (ibkr.pending_quantities). Each run places its orders whole, so a symbol's pending
    order is the plan's, and the plan's buys fit its cash. Raises Refused when a pending order is
    any other, however small, which the operator cancels in TWS before a rerun, or when a new sell
    would exceed the shares held less pending sells.
    """

    def big_enough(batch: dict[str, float]) -> dict[str, int]:
        whole = {s: math.trunc(q) for s, q in batch.items()}
        return {s: q for s, q in whole.items() if q and abs(q) * prices[s] >= min_notional}

    wanted = {s for s, w in target_weights.items() if w} | {s for s, q in positions.items() if q}
    deltas = {s: target_weights.get(s, 0.0) * nav / prices[s] - positions.get(s, 0) for s in wanted}
    sells = big_enough({s: d for s, d in deltas.items() if d < 0})
    # fsum: an exact sum, so set and dict order, which change between processes, cannot move a
    # share across a whole-share boundary and make a rerun refuse its own pending orders.
    cash = nav * (1 - CASH_BUFFER) - math.fsum(
        q * prices[s] for batch in (positions, sells) for s, q in batch.items()
    )
    buy_value = math.fsum(d * prices[s] for s, d in deltas.items() if d > 0)
    scale = min(1.0, max(cash, 0.0) / buy_value) if buy_value else 0.0
    day = {**sells, **big_enough({s: d * scale for s, d in deltas.items() if d > 0})}
    if off := {s: q for s, q in pending.items() if q and q != day.get(s, 0)}:
        raise Refused(f"pending {off} is not the plan {day}; cancel those in TWS, then rerun")
    todo = {s: q for s, q in day.items() if not pending.get(s)}
    owned = {s: positions.get(s, 0) + min(pending.get(s, 0), 0) for s in todo}
    if short := {s: q for s, q in todo.items() if q < 0 and owned[s] + q < 0}:
        raise Refused(f"sells {short} exceed shares held less pending sells {pending}")
    return sorted((Order(s, q) for s, q in todo.items()), key=lambda o: (o.quantity > 0, o.symbol))
