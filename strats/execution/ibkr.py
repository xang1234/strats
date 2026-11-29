"""IBKR: the run that guards every order, and the only code that imports ib_async.

ib_async is the optional `ibkr` extra, so it is imported when IBKR() connects, never at import.
"""

import os
import time as clock
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from strats.execution import plan
from strats.execution.plan import Instrument, Order, Refused

NEW_YORK = ZoneInfo("America/New_York")
PAPER_PREFIX = "DU"  # IBKR paper account ids start with DU
EARLY_CLOSE_MARGIN = timedelta(minutes=15)  # how long before an early close MOC entry stops
DONE = frozenset({"Filled", "Cancelled", "ApiCancelled", "Inactive"})  # ib_async DoneStates


def order_ref(portfolio: str, today: date) -> str:
    return f"strats-{portfolio}-{today.isoformat()}"


def run(
    broker,
    portfolio: str,
    target: plan.Target,
    instruments: Mapping[str, Instrument],
    prices: Mapping[str, float],
    now: datetime,
    dry_run: bool,
) -> list[Order]:
    """Plan today's market-on-close batch and place it unless dry_run. Returns the batch.

    broker is IBKR or a fake with the same methods. Raises Refused, with nothing placed, for an
    account that is not paper, a holding or target outside instruments, a non-trading day, a time
    past the batch's earliest cutoff, or any order whatIf rejects. A dry run makes every check.
    """
    account = broker.account()
    if not account.startswith(PAPER_PREFIX):
        raise Refused(f"account {account} is not a paper account (ids start {PAPER_PREFIX})")
    today = now.astimezone(NEW_YORK).date()
    ref = order_ref(portfolio, today)
    positions, pending = broker.positions(), broker.pending(ref)
    targeted = {s for s, w in target.weights.items() if w}
    # ponytail: the account is strats' alone, so a holding it cannot price refuses the run.
    if unknown := sorted({*positions, *pending, *targeted} - set(instruments)):
        raise Refused(f"{unknown} are not in instruments.toml, so strats cannot price them")
    if not plan.should_trade(target, positions, pending):
        print("no sleeve fills today and the account holds its universe; nothing to do")
        return []
    # ponytail: NAV at yesterday's closes, not live NetLiquidation, so every run in a day plans
    # from the same NAV and a rerun nets to zero against its own pending orders.
    nav = broker.cash() + sum(q * prices[s] for s, q in positions.items())
    batch = plan.orders(target.weights, nav, positions, pending, prices)
    _print_plan(ref, nav, target, positions, pending, prices, batch)
    if not batch:
        return []

    closes = {o.symbol: broker.session_close(instruments[o.symbol], today) for o in batch}
    if None in closes.values():
        raise Refused(f"{today} is not a trading day")
    cutoff = min(
        min(datetime.combine(today, instruments[s].moc_cutoff, NEW_YORK), end - EARLY_CLOSE_MARGIN)
        for s, end in closes.items()
    )
    if now >= cutoff:
        raise Refused(f"past the market-on-close cutoff {cutoff:%H:%M} New York time")
    rejected = {o.symbol: why for o in batch if (why := broker.what_if(instruments[o.symbol], o))}
    if rejected:
        raise Refused(f"whatIf rejected {rejected}; placed none of the batch")
    if dry_run:
        print("dry run: placed nothing")
        return batch
    broker.place([(instruments[o.symbol], o) for o in batch], ref)
    print(f"placed {len(batch)} market-on-close orders tagged {ref}")
    return batch


def _print_plan(ref, nav, target, positions, pending, prices, batch) -> None:
    by_symbol = {o.symbol: o.quantity for o in batch}
    symbols = sorted({*positions, *pending, *(s for s, w in target.weights.items() if w)})
    print(f"{ref}  nav {nav:,.0f} at last closes")
    print(f"{'symbol':<8}{'target':>8}{'held':>10}{'pending':>10}{'close':>10}{'order':>10}")
    for s in symbols:
        print(
            f"{s:<8}{target.weights.get(s, 0.0):>8.3f}{positions.get(s, 0):>10g}"
            f"{pending.get(s, 0):>10g}{prices[s]:>10.2f}{by_symbol.get(s, 0):>+10d}"
        )


def pending_quantities(trades: Iterable, ref: str) -> dict[str, float]:
    """Signed unfilled shares per symbol across open ib_async Trades tagged ref."""
    out: dict[str, float] = {}
    for t in trades:
        if t.order.orderRef != ref or t.orderStatus.status in DONE:
            continue
        left = t.order.totalQuantity - t.orderStatus.filled
        sign = 1 if t.order.action == "BUY" else -1
        out[t.contract.symbol] = out.get(t.contract.symbol, 0) + sign * left
    return out


def moc_order_fields(order: Order, ref: str, account: str) -> dict:
    """ib_async Order fields for a market-on-close day order tagged ref."""
    return {
        "action": "BUY" if order.quantity > 0 else "SELL",
        "totalQuantity": abs(order.quantity),
        "orderType": "MOC",
        "tif": "DAY",
        "orderRef": ref,
        "account": account,
    }


class IBKR:
    """ib_async behind the calls run() makes, in strats' types. tests/test_execution.py's FakeIB
    has the same methods."""

    def __init__(self) -> None:
        try:
            import ib_async
        except ImportError as missing:
            raise ImportError("trading needs the ibkr extra: uv run --extra ibkr") from missing
        self._ib_async = ib_async
        self.ib = ib_async.IB()
        self.ib.RaiseRequestErrors = True  # a failed whatIf raises instead of returning []
        self.ib.RequestTimeout = 30
        self.ib.connect(
            os.environ.get("STRATS_IB_HOST", "127.0.0.1"),
            int(os.environ.get("STRATS_IB_PORT", "7497")),  # TWS paper
            clientId=int(os.environ.get("STRATS_IB_CLIENT_ID", "1")),
        )
        accounts = self.ib.managedAccounts()
        if len(accounts) != 1:
            self.ib.disconnect()
            raise Refused(f"expected one account on this login, got {accounts}")
        self._account = accounts[0]

    def disconnect(self) -> None:
        self.ib.disconnect()

    def account(self) -> str:
        return self._account

    def cash(self) -> float:
        # ponytail: orders are sized in USD, so a non-USD base currency refuses.
        values = self.ib.accountSummary(self._account)
        cash = [v for v in values if v.tag == "TotalCashValue"]
        if [v.currency for v in cash] != ["USD"]:
            raise Refused(f"TotalCashValue is in {[v.currency for v in cash]}, not one USD value")
        return float(cash[0].value)

    def positions(self) -> dict[str, float]:
        held: dict[str, float] = {}
        for p in self.ib.positions(self._account):
            c = p.contract
            key = c.symbol if c.secType == "STK" else f"{c.symbol}:{c.secType}:{c.conId}"
            if p.position:
                held[key] = held.get(key, 0) + p.position
        return held

    def pending(self, ref: str) -> dict[str, float]:
        return pending_quantities(self.ib.reqAllOpenOrders(), ref)

    def session_close(self, instrument: Instrument, today: date) -> datetime | None:
        [details] = self.ib.reqContractDetails(self._contract(instrument))
        for session in details.liquidSessions():
            if session.start.astimezone(NEW_YORK).date() == today:
                return session.end
        return None

    def what_if(self, instrument: Instrument, order: Order) -> str | None:
        """None when IBKR accepts the order's margin, else why not."""
        moc = self._ib_async.Order(**moc_order_fields(order, "", self._account))
        try:
            state = self.ib.whatIfOrder(self._contract(instrument), moc)
        except (self._ib_async.RequestError, TimeoutError) as failed:
            return str(failed) or type(failed).__name__
        return None if state else "no whatIf answer"

    def place(self, batch: list[tuple[Instrument, Order]], ref: str) -> None:
        trades = [
            self.ib.placeOrder(
                self._contract(i), self._ib_async.Order(**moc_order_fields(o, ref, self._account))
            )
            for i, o in batch
        ]
        deadline = clock.monotonic() + 10
        while any(t.orderStatus.status == "PendingSubmit" for t in trades):
            if clock.monotonic() > deadline:
                raise TimeoutError("TWS has not acknowledged every order; rerun to reconcile")
            self.ib.waitOnUpdate(timeout=1)
        if dead := [t.contract.symbol for t in trades if t.orderStatus.status in DONE]:
            raise RuntimeError(f"IBKR rejected or cancelled orders for {dead}; see TWS")

    def _contract(self, i: Instrument):
        return self._ib_async.Contract(
            symbol=i.symbol,
            secType=i.sec_type,
            exchange=i.exchange,
            primaryExchange=i.primary_exchange,
            currency=i.currency,
        )
