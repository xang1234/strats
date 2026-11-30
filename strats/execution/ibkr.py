"""IBKR: the run that guards every order, and the only code that imports ib_async.

ib_async is the optional `ibkr` extra, so it is imported when IBKR() connects, never at import.

strats assumes it is the only writer to the paper account: one TWS, client ID 1, and no manual
orders during a run. The open-orders request is a snapshot, so an order that another session or a
person places between that read and place() can be duplicated.

Order status is only as fresh as ib_async's cache. TWS does not promise an orderStatus callback for
every change, and ib_async 2.1.0 keeps a known trade's cached status when an openOrder snapshot
alone reports it PendingCancel, so a sell being cancelled can still read as funding a buy. Such a
buy, like one whose sell is cancelled at the auction, leaves cash short until the next run replans.
"""

import math
import os
import sys
import time as clock
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from strats.execution import plan
from strats.execution.plan import Instrument, Order, Refused

NEW_YORK = ZoneInfo("America/New_York")
PAPER_PREFIX = "DU"  # IBKR paper account ids start with DU
EARLY_CLOSE_MARGIN = timedelta(minutes=15)  # how long before an early close MOC entry stops
DONE = frozenset({"Filled", "Cancelled", "ApiCancelled", "Inactive"})  # ib_async DoneStates
ACCEPTED = frozenset({"PreSubmitted", "Submitted"})  # TWS holds the order for the close
ACK_SECONDS = 10  # how long TWS has to accept each placed order
# ponytail: TWS takes one connection per clientId, so one fixed id lets one run connect at a time
# and TWS is the lock. Every run on one TWS shares it, whatever its portfolio.
CLIENT_ID = 1
CLIENT_ID_IN_USE = 326  # the TWS error for a second connection on a clientId
UNSET_DOUBLE = sys.float_info.max  # ib_async.util.UNSET_DOUBLE: IBKR sent no value


def order_ref(portfolio: str, today: date) -> str:
    return f"strats-{portfolio}-{today.isoformat()}"


def require_paper(broker) -> None:
    if not (account := broker.account()).startswith(PAPER_PREFIX):
        raise Refused(f"account {account} is not a paper account (ids start {PAPER_PREFIX})")


def run(
    broker,
    portfolio: str,
    target: plan.Target,
    instruments: Mapping[str, Instrument],
    closes: pd.DataFrame,
    today: date,
    now: Callable[[], datetime],
    dry_run: bool,
) -> list[Order]:
    """Plan today's market-on-close batch and place it unless dry_run. Returns the batch.

    broker is IBKR or a fake with the same methods, closes the instruments' daily closes through
    yesterday, today the New York date the target was planned for, which names the ref and the
    sessions, and now the wall clock. Raises Refused, with nothing placed, for an account that is
    not paper, an open order strats did not place today, a holding or symbol outside instruments,
    pending sells the holdings do not cover, data that does not end at the previous session, a NAV
    at or below zero, a non-trading day, a time past the batch's earliest cutoff, or any order
    whatIf rejects. A dry run makes every check. Pending orders and the clock are read again just
    before each order, and a run whose pending orders changed, or that reaches the cutoff or leaves
    today, raises Refused naming the orders it placed.
    Runs never overlap, as IBKR connects on CLIENT_ID.
    """
    require_paper(broker)
    ref = order_ref(portfolio, today)
    positions, pending = broker.positions(instruments), broker.pending(ref, instruments)
    targeted = {s for s, w in target.weights.items() if w}
    # ponytail: the account is strats' alone, so a holding it cannot price refuses the run.
    if unknown := sorted({*positions, *pending, *targeted, *target.universe} - set(instruments)):
        raise Refused(f"{unknown} are not in instruments.toml, so strats cannot price them")
    if uncovered := {s: q for s, q in pending.items() if q < 0 and positions.get(s, 0) + q < 0}:
        raise Refused(f"pending sells {uncovered} exceed shares held {dict(positions)}")
    if target.universe:
        sessions = {broker.previous_session(instruments[s], today) for s in target.universe}
        ends = {target.as_of.date(), closes.index[-1].date()}
        if ends != sessions:
            raise Refused(
                f"data ends {sorted(map(str, ends))} but the previous session is "
                f"{sorted(map(str, sessions))}; a stale close would replay or skip a fill day"
            )
    if not plan.should_trade(target, positions):
        print("no sleeve fills today and the account holds its universe; nothing to do")
        return []
    # ponytail: NAV at yesterday's closes, not live NetLiquidation, so every run in a day plans
    # from the same NAV and a rerun nets to zero against its own pending orders.
    prices = closes.iloc[-1]
    nav = broker.cash() + math.fsum(q * prices[s] for s, q in positions.items())
    if nav <= 0:
        raise Refused(f"NAV {nav:,.0f} at last closes is not positive")
    weights = plan.hold(target, positions, prices, nav)
    batch = plan.orders(weights, nav, positions, pending, prices)
    _print_plan(ref, nav, weights, positions, pending, prices, batch)
    if not batch:
        return []

    bells = {o.symbol: broker.session_close(instruments[o.symbol], today) for o in batch}
    if None in bells.values():
        raise Refused(f"{today} is not a trading day")
    cutoff = min(
        min(datetime.combine(today, instruments[s].moc_cutoff, NEW_YORK), end - EARLY_CLOSE_MARGIN)
        for s, end in bells.items()
    )
    rejected = {o.symbol: why for o in batch if (why := broker.what_if(instruments[o.symbol], o))}
    if rejected:
        raise Refused(f"whatIf rejected {rejected}; placed none of the batch")

    def check_clock(placed: int) -> None:
        at = now().astimezone(NEW_YORK)
        if at >= cutoff or at.date() != today:
            raise Refused(
                f"the clock reads {at:%Y-%m-%d %H:%M} New York time, not {today} before "
                f"{cutoff:%H:%M}; placed {batch[:placed]}, did not place {batch[placed:]}"
            )

    expected = dict(pending)

    def check_pending(placed: int) -> None:
        # The buys spend the sells' proceeds, so a pending or just-placed order TWS cancelled or
        # stopped holding stops the batch before the next order goes in.
        # ponytail: a cancel after the last order, at the auction, can still leave a buy unfunded;
        # the next run plans from the cash that left.
        try:
            now_pending = broker.pending(ref, instruments)
        except Refused as why:
            raise Refused(
                f"{why}; placed {batch[:placed]}, did not place {batch[placed:]}"
            ) from why
        if now_pending != expected:
            raise Refused(
                f"pending orders changed from {expected} to {now_pending}; "
                f"placed {batch[:placed]}, did not place {batch[placed:]}"
            )

    check_pending(0)  # whatIf takes seconds an order, so a dry run sees what changed meanwhile
    check_clock(0)
    if dry_run:
        print("dry run: placed nothing")
        return batch
    for placed, o in enumerate(batch):
        if placed:
            check_pending(placed)
        check_clock(placed)  # the last call before the submit: place() sends no request first
        broker.place(instruments[o.symbol], o, ref)
        expected[o.symbol] = expected.get(o.symbol, 0) + o.quantity
    print(f"placed {len(batch)} market-on-close orders tagged {ref}")
    return batch


def _print_plan(ref, nav, weights, positions, pending, prices, batch) -> None:
    by_symbol = {o.symbol: o.quantity for o in batch}
    symbols = sorted({*positions, *pending, *(s for s, w in weights.items() if w)})
    print(f"{ref}  nav {nav:,.0f} at last closes")
    print(f"{'symbol':<8}{'target':>8}{'held':>10}{'pending':>10}{'close':>10}{'order':>10}")
    for s in symbols:
        print(
            f"{s:<8}{weights.get(s, 0.0):>8.3f}{positions.get(s, 0):>10g}"
            f"{pending.get(s, 0):>10g}{prices[s]:>10.2f}{by_symbol.get(s, 0):>+10d}"
        )


def pending_quantities(trades: Iterable, ref: str, symbols: Mapping[int, str]) -> dict[str, float]:
    """Signed unfilled shares per symbol across live ib_async Trades, all of which carry ref, keyed
    like positions by symbol_of(contract, symbols).

    Raises Refused when a live order is not one TWS holds for the close (PendingSubmit,
    PendingCancel and the like), as it can neither fund nor fill the plan, when a live order has
    any other orderRef, empty included: TWS reports orders
    from other clients, manual orders and some orders after a restart with no ref, and strats
    cannot net what it cannot attribute. Also raises when one symbol has unfilled buys and sells,
    so each value is one direction's gross shares and pending sells never hide behind buys.
    """
    out: dict[str, float] = {}
    foreign, both_ways, unsettled = [], set(), []
    for t in trades:
        if t.orderStatus.status in DONE:
            continue
        if t.orderStatus.status not in ACCEPTED:
            unsettled.append(f"{t.order.action} {t.contract.symbol} {t.orderStatus.status}")
        if t.order.orderRef != ref:
            foreign.append(f"{t.order.action} {t.contract.symbol} ref {t.order.orderRef!r}")
            continue
        sign, key = 1 if t.order.action == "BUY" else -1, symbol_of(t.contract, symbols)
        left = sign * (t.order.totalQuantity - t.orderStatus.filled)
        if out.get(key, 0) * left < 0:
            both_ways.add(key)
        out[key] = out.get(key, 0) + left
    if foreign:
        raise Refused(f"open orders not placed by this run's ref {ref}: {foreign}; cancel them")
    if unsettled:
        raise Refused(f"orders TWS does not hold for the close: {unsettled}; rerun once settled")
    if both_ways:
        raise Refused(f"{sorted(both_ways)} have pending buys and sells; cancel one side in TWS")
    return out


def fill_line(fill, symbols: Mapping[int, str]) -> dict:
    """An ib_async Fill as a fills-file line, its symbol keyed like positions by symbol_of, its
    shares signed. commission is None until TWS sends the execution's commission report with a
    value. No check here refuses: a line for another portfolio's fill must not stop this one's."""
    e, report = fill.execution, fill.commissionReport
    commission = None
    # ib_async starts each Fill with an empty report, and an UNSET_DOUBLE commission is no value.
    if e.execId and report.execId == e.execId and math.isfinite(report.commission):
        commission = report.commission if report.commission != UNSET_DOUBLE else None
    return {
        "exec_id": e.execId,
        "order_ref": e.orderRef,
        "time": e.time.isoformat(),
        "symbol": symbol_of(fill.contract, symbols),
        "shares": e.shares if e.side == "BOT" else -e.shares,
        "price": e.price,
        "commission": commission,
        "commission_currency": report.currency if commission is not None else None,
    }


def symbol_of(c, symbols: Mapping[int, str]) -> str:
    """The instrument symbol whose resolved conId is contract c's, else c's full identity, which
    names no instrument, so run() refuses it."""
    return symbols.get(c.conId) or f"{c.symbol}:{c.secType}:{c.currency}:{c.conId}"


def what_if_problem(state) -> str | None:
    """Why an ib_async whatIf OrderState does not clear its order, or None when it does."""
    if state.warningText:
        return state.warningText
    if not state.status or state.status in DONE:
        return f"whatIf status is {state.status or 'empty'}"
    try:
        margin, equity = float(state.initMarginAfter), float(state.equityWithLoanAfter)
    except (TypeError, ValueError):  # None or not a number
        margin = equity = math.nan
    if not all(math.isfinite(v) and v != UNSET_DOUBLE for v in (margin, equity)):
        return "whatIf sent no initMarginAfter or equityWithLoanAfter"
    if margin > equity:
        return f"initial margin after {margin:,.0f} would exceed equity with loan {equity:,.0f}"
    return None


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
        self._looked_up: dict[str, object] = {}
        self.ib.RaiseRequestErrors = True  # a failed request raises instead of returning []
        self.ib.RequestTimeout = 30
        in_use = []

        def on_error(req_id, code, message, *_):
            if code == CLIENT_ID_IN_USE:
                in_use.append(message)

        self.ib.errorEvent += on_error
        try:
            self.ib.connect(
                os.environ.get("STRATS_IB_HOST", "127.0.0.1"),
                int(os.environ.get("STRATS_IB_PORT", "7497")),  # TWS paper
                clientId=CLIENT_ID,
                timeout=30,
                raiseSyncErrors=True,  # a startup sync that timed out raises, not half a cache
            )
        except OSError as failed:  # TimeoutError and ConnectionError among them
            # ib_async 2.1.0 logs 326, then times out waiting for an API start that never comes.
            if in_use:
                raise Refused(
                    f"clientId {CLIENT_ID} is in use: another strats run is connected; {in_use[0]}"
                ) from failed
            raise Refused(f"cannot connect to TWS: {failed!r}") from failed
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
        # TotalCashValue sums every currency's cash in the base currency; only USD buys the ETFs.
        # New TWS logins prefix the tag with $LEDGER.
        account = self.ib.accountValues(self._account)
        if any(v.tag == "AccountReady" and v.value.lower() != "true" for v in account):
            raise Refused("TWS reports the account is resetting, so its values can be stale")
        tags = {"CashBalance", "$LEDGER-CashBalance"}
        usd = {v.value for v in account if v.tag in tags and v.currency == "USD"}
        if len(usd) != 1:
            raise Refused(f"want one USD CashBalance, got {sorted(usd)}")
        return min(float(cash[0].value), float(usd.pop()))

    def positions(self, instruments: Mapping[str, Instrument]) -> dict[str, float]:
        """Shares held per instrument. A contract that is not one an instrument names keys by its
        full contract, so run() refuses it as outside instruments.toml."""
        symbols = self._symbols(instruments)
        held: dict[str, float] = {}
        for p in self.ib.reqPositions():  # asks TWS now; IB.positions() is the startup cache
            if p.account == self._account and p.position:
                key = symbol_of(p.contract, symbols)
                held[key] = held.get(key, 0) + p.position
        return held

    def pending(self, ref: str, instruments: Mapping[str, Instrument]) -> dict[str, float]:
        """pending_quantities of every open order, including the ones this connection placed:
        place() sends the resolved conId, so ib_async keeps it on them."""
        return pending_quantities(self.ib.reqAllOpenOrders(), ref, self._symbols(instruments))

    def fills(self, instruments: Mapping[str, Instrument]) -> list[dict]:
        """fill_line of each execution TWS served at connect. ib_async keeps those Fills and adds
        each commission report as it arrives; a second reqExecutions() returns copies of seen
        executions whose reports never arrive."""
        symbols = self._symbols(instruments)  # its requests also let late reports land
        return [fill_line(f, symbols) for f in self.ib.fills()]

    def previous_session(self, instrument: Instrument, today: date) -> date:
        """The contract's last trading session before today, from IBKR's historical schedule."""
        try:
            schedule = self.ib.reqHistoricalSchedule(self._contract(instrument), 10)
            days = [d for s in schedule.sessions if (d := date.fromisoformat(s.refDate)) < today]
        except (self._ib_async.RequestError, TimeoutError, ValueError) as failed:
            raise Refused(f"no trading schedule for {instrument.symbol}: {failed}") from failed
        if not days:
            raise Refused(f"no trading session for {instrument.symbol} in the 10 days before today")
        return max(days)

    def session_close(self, instrument: Instrument, today: date) -> datetime | None:
        details = self._details(instrument)
        if not details.timeZoneId:
            raise Refused(f"{instrument.symbol}: TWS gave its contract no time zone")
        for session in details.liquidSessions():
            if session.start.astimezone(NEW_YORK).date() == today:
                return session.end
        return None

    def what_if(self, instrument: Instrument, order: Order) -> str | None:
        """None when IBKR accepts the order's margin, else why not."""
        moc = self._ib_async.Order(**moc_order_fields(order, "", self._account))
        try:
            state = self.ib.whatIfOrder(self._resolved(instrument), moc)
        except (self._ib_async.RequestError, TimeoutError) as failed:
            return str(failed) or type(failed).__name__
        return what_if_problem(state) if state else "no whatIf answer"

    def place(self, instrument: Instrument, order: Order, ref: str) -> None:
        """Place one order and return once TWS holds it for the close, else raise."""
        trade = self.ib.placeOrder(
            self._resolved(instrument),
            self._ib_async.Order(**moc_order_fields(order, ref, self._account)),
        )
        deadline = clock.monotonic() + ACK_SECONDS
        while (status := trade.orderStatus.status) not in ACCEPTED:
            # ValidationError can be transient (Warning 399 before 09:30 leaves the order live), so
            # only a done state or the ack deadline fails it.
            if status in DONE or clock.monotonic() > deadline:
                raise RuntimeError(
                    f"TWS left the {order} order {status}, not accepted; see TWS, then rerun"
                )
            self.ib.waitOnUpdate(timeout=1)

    def _resolved(self, instrument: Instrument):
        """The instrument's contract with the conId TWS resolved, routed as instruments.toml says.
        whatIf and place send this one contract, and place() sends no request before it."""
        contract = self._contract(instrument)
        contract.conId = self._details(instrument).contract.conId
        return contract

    def _details(self, instrument: Instrument):
        """ContractDetails of the one contract an instrument's fields name, else Refused. Looked
        up once a connection, so place() makes no request between the clock and the order."""
        if instrument.symbol in self._looked_up:
            return self._looked_up[instrument.symbol]
        try:
            details = self.ib.reqContractDetails(self._contract(instrument))
        except (self._ib_async.RequestError, TimeoutError) as failed:
            raise Refused(f"no contract details for {instrument.symbol}: {failed}") from failed
        if len(details) != 1:
            raise Refused(f"{instrument.symbol}: want one contract, got {len(details)}")
        self._looked_up[instrument.symbol] = details[0]
        return details[0]

    def _symbols(self, instruments: Mapping[str, Instrument]) -> dict[int, str]:
        """Each instrument's symbol by the conId TWS resolves its fields to."""
        return {self._details(i).contract.conId: s for s, i in instruments.items()}

    def _contract(self, i: Instrument):
        return self._ib_async.Contract(
            symbol=i.symbol,
            secType=i.sec_type,
            exchange=i.exchange,
            primaryExchange=i.primary_exchange,
            currency=i.currency,
        )
