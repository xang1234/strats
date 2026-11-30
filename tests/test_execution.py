import contextlib
import dataclasses
import os
import subprocess
import sys
import tomllib
import types
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from strats import cli, data, gates
from strats.execution import ibkr, plan
from strats.execution.plan import Order
from strats.spec import Spec
from strats.strategies import faber_gtaa

PRICES = {"SPY": 500.0, "IEF": 100.0}
CLOSES = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-27"])  # Thanksgiving skipped
FRIDAY = CLOSES[-1]


def book(rows: dict[str, dict[str, float]], share=1.0, universe=("SPY", "IEF"), closes=CLOSES):
    weights = pd.DataFrame.from_dict(rows, orient="index")
    weights.index = pd.DatetimeIndex(weights.index)
    # Yesterday's run knew the rows dated up to the bar before closes[-1].
    return share, universe, weights, closes, weights.loc[: closes[-2]]


def strategy(signal_lag=1, id="dummy"):
    spec = Spec(
        id=id,
        source="own",
        url=None,
        published=None,
        in_sample=(date(2011, 1, 3), date(2015, 12, 31)),
        universe=("SPY", "IEF"),
        rebalance="D",
        signal_lag=signal_lag,
        claims={"cagr": 0.1},
        tolerance={"cagr": 0.01},
        oos_pass={"years_min": 1, "cagr_min": 0.0},
        cost_bps=1.0,
    )
    return types.SimpleNamespace(SPEC=spec, weights=lambda prices: None)


def test_two_sleeves_whose_trades_cancel_net_to_no_orders():
    # A moves SPY 0.4 -> 0.6 and B moves SPY 0.6 -> 0.4, so the 50/50 blend stays 0.5 / 0.5.
    a = book({"2026-11-25": {"SPY": 0.4, "IEF": 0.6}, "2026-11-27": {"SPY": 0.6, "IEF": 0.4}}, 0.5)
    b = book({"2026-11-25": {"SPY": 0.6, "IEF": 0.4}, "2026-11-27": {"SPY": 0.4, "IEF": 0.6}}, 0.5)
    target = plan.target([a, b])
    assert target.fills_today and target.as_of == FRIDAY
    assert target.weights.to_dict() == pytest.approx({"SPY": 0.5, "IEF": 0.5})
    held = {"SPY": 100, "IEF": 500}  # 50,000 each of a 100,000 NAV
    assert plan.orders(target.weights, 100_000, held, {}, PRICES) == []


def test_every_run_in_a_day_plans_one_batch_and_orders_only_what_is_not_pending():
    # 60/40 of 100,000 cash keeps 2% back: 98% of 120 SPY is 117.6, of 400 IEF 392.
    weights = {"SPY": 0.6, "IEF": 0.4}
    assert plan.orders(weights, 100_000, {}, {}, PRICES) == [Order("IEF", 392), Order("SPY", 117)]
    assert plan.orders(weights, 100_000, {}, {"IEF": 392, "SPY": 117}, PRICES) == []
    assert plan.orders(weights, 100_000, {}, {"IEF": 392}, PRICES) == [Order("SPY", 117)]


def test_sells_come_first_and_fund_buys_and_quantities_round_toward_zero():
    # No cash: selling all 20 SPY (10,000) pays for 98 IEF at 100, with 2% of NAV kept as cash.
    assert plan.orders({"IEF": 1.0}, 10_000, {"SPY": 20}, {}, PRICES) == [
        Order("SPY", -20),
        Order("IEF", 98),
    ]
    # Half of 10,200 is 10.2 SPY, so 20.8 held sells 10.6, rounded toward zero to 10.
    assert plan.orders({"SPY": 0.5}, 10_200, {"SPY": 20.8}, {}, PRICES) == [Order("SPY", -10)]


def test_buys_spend_the_cash_left_less_the_buffer():
    # NAV 10,000 = 9,950 cash + 1 SPY at 50. Selling it is under the $100 minimum and 200 stays
    # back, so 9,750 buys 97 IEF, not the 100 that 100% of NAV asks for.
    prices = {"SPY": 50.0, "IEF": 100.0}
    assert plan.orders({"IEF": 1.0}, 10_000, {"SPY": 1}, {}, prices) == [Order("IEF", 97)]


@pytest.mark.parametrize(
    "held, pending, target, after_cancel",
    [
        ({}, {"SPY": 120}, 0.3, [Order("SPY", 60)]),  # 120 to buy, then the target fell to 60
        ({"SPY": 100}, {"SPY": 20}, 0.3, [Order("SPY", -40)]),  # held 100, 20 more to buy
        ({"SPY": 100}, {"SPY": -60}, 0.5, []),  # held 100, 60 to sell, then the target rose to 100
    ],
    ids=["sell-unowned", "sell-against-a-buy", "buy-against-a-sell"],
)
def test_an_order_never_opposes_a_pending_one(held, pending, target, after_cancel):
    with pytest.raises(plan.Refused):
        plan.orders({"SPY": target}, 100_000, held, pending, PRICES)
    # The operator cancels the pending order in TWS, and the rerun trades from what is held.
    assert plan.orders({"SPY": target}, 100_000, held, {}, PRICES) == after_cancel


def test_pending_sells_above_the_holding_refuse_when_the_rest_is_under_the_minimum():
    # Selling all 100 IEF is pending as 101, and the 1-share difference is $50, under $100.
    prices = {"SPY": 500.0, "IEF": 50.0}
    with pytest.raises(plan.Refused):
        plan.orders({"SPY": 1.0}, 100_000, {"IEF": 100}, {"IEF": -101}, prices)


def test_a_pending_order_under_the_minimum_still_counts():
    # 1,000 cash with a $99 SPY buy pending. The plan wants no SPY and 10 IEF at 98 ($980), so
    # placing IEF beside the pending SPY would commit 1,079.
    prices = {"SPY": 99.0, "IEF": 98.0}
    with pytest.raises(plan.Refused):
        plan.orders({"IEF": 1.0}, 1_000, {}, {"SPY": 1}, prices)
    # 802 cash and 2 SPY with one SPY sell pending. The plan sells both to buy the same IEF, and
    # the second $99 share is under the minimum, so placing IEF would leave 802 + 99 - 980 = -79.
    with pytest.raises(plan.Refused):
        plan.orders({"IEF": 1.0}, 1_000, {"SPY": 2}, {"SPY": -1}, prices)
    assert plan.orders({"IEF": 1.0}, 1_000, {}, {}, prices) == [Order("IEF", 10)]


def test_orders_under_the_minimum_notional_are_skipped():
    prices = {"IEF": 50.0}  # 50% of 100,000 is 1,000 shares
    assert plan.orders({"IEF": 0.5}, 100_000, {"IEF": 999}, {}, prices) == []  # $50
    assert plan.orders({"IEF": 0.5}, 100_000, {"IEF": 998}, {}, prices) == [Order("IEF", 2)]


@pytest.mark.parametrize(
    "row_date, fills",
    [
        ("2026-11-27", True),  # dated the last close: signal yesterday, fill today
        ("2026-11-26", True),  # a holiday: its first close is 11-27, so it also fills today
        ("2026-11-25", False),  # filled at the 11-27 close
        ("2026-11-30", False),  # after the last close: not yet in force, so 11-25's row rules
    ],
)
def test_should_trade_on_the_fill_day_only_once_deployed(row_date, fills):
    rows = {"2026-11-25": {"SPY": 1.0}, row_date: {"SPY": 0.5}}
    target = plan.target([book(rows)])
    assert plan.should_trade(target, {"SPY": 10}) is fills
    assert plan.should_trade(target, {}) is True  # first deployment trades any day
    assert target.weights["SPY"] == (1.0 if row_date == "2026-11-30" else 0.5)


@pytest.mark.parametrize(
    "rows", [{"SPY": -0.2, "IEF": 0.5}, {"SPY": 0.7, "IEF": 0.4}], ids=["short", "levered"]
)
def test_a_blend_that_is_short_or_above_one_refuses(rows):
    with pytest.raises(plan.Refused):
        plan.target([book({"2026-11-25": rows})])


def test_only_gate_2_sleeves_with_signal_lag_1_are_eligible():
    registry = {
        "good": strategy(id="good"),
        "lag0": strategy(signal_lag=0, id="lag0"),
        "gate1": strategy(id="gate1"),
    }
    gate = {id(registry["gate1"]): 1}
    sleeves = [plan.Sleeve(s, 0.2) for s in ("good", "lag0", "gate1", "missing")]
    kept, refused = plan.eligible(sleeves, registry, lambda s: (gate.get(id(s), 2), s))
    assert [(sleeve.id, s) for sleeve, s in kept] == [("good", registry["good"])]
    assert set(refused) == {"lag0", "gate1", "missing"}
    assert "signal_lag 0" in refused["lag0"] and "gate is 1" in refused["gate1"]


def test_portfolio_and_instrument_files_are_checked():
    assert plan.sleeves({"sleeves": {"a": 0.6, "b": 0.4}}) == [
        plan.Sleeve("a", 0.6),
        plan.Sleeve("b", 0.4),
    ]
    for bad in ({}, {"a": 0.7, "b": 0.4}, {"a": 0}, {"a": True}, {"a": "0.5"}):
        with pytest.raises(plan.Refused):
            plan.sleeves(bad if not bad else {"sleeves": bad})
    spy = plan.instruments({"SPY": {"primary_exchange": "ARCA"}})["SPY"]
    assert (spy.sec_type, spy.exchange, spy.currency, spy.moc_cutoff) == (
        "STK",
        "SMART",
        "USD",
        time(15, 45),
    )
    for bad in (
        {"SPY": {}},
        {"SPY": {"primary_exchange": "ARCA", "typo": 1}},
        {"SPY": {"primary_exchange": "ARCA", "currency": "CAD"}},  # orders are sized in USD
    ):
        with pytest.raises(plan.Refused):
            plan.instruments(bad)


def test_the_repo_config_files_parse():
    root = Path(__file__).parents[1]
    instruments = plan.instruments(tomllib.loads((root / "instruments.toml").read_text()))
    assert plan.sleeves(tomllib.loads((root / "portfolios" / "paper.toml").read_text()))
    assert set(instruments) >= {"SPY", "EFA", "IEF", "VNQ", "DBC"}


def test_nothing_imports_ib_async():
    import strats.cli
    import strats.execution.ibkr  # noqa: F401

    assert "ib_async" not in sys.modules


NY = ibkr.NEW_YORK
MONDAY_3PM = datetime(2026, 11, 30, 15, 0, tzinfo=NY)
MONDAY = MONDAY_3PM.date()
REF = "strats-paper-2026-11-30"
INSTRUMENTS = plan.instruments(
    {"SPY": {"primary_exchange": "ARCA"}, "IEF": {"primary_exchange": "NASDAQ"}}
)
CLOSE_FRAME = pd.DataFrame([PRICES], index=[FRIDAY])
TARGET = plan.Target(pd.Series({"SPY": 0.6, "IEF": 0.4}), True, frozenset({"SPY", "IEF"}), FRIDAY)
FIRST_BATCH = [("IEF", 392, REF), ("SPY", 117, REF)]  # 98% of 40% and 60% of 100,000 cash


def ib_trade(symbol, quantity, ref, status="PreSubmitted", filled=0, currency="USD"):
    """An ib_async Trade as reqAllOpenOrders returns it."""
    return types.SimpleNamespace(
        contract=types.SimpleNamespace(
            symbol=symbol, secType="STK", currency=currency, conId=listing(symbol, "STK", currency)
        ),
        order=types.SimpleNamespace(
            orderRef=ref, action="BUY" if quantity > 0 else "SELL", totalQuantity=abs(quantity)
        ),
        orderStatus=types.SimpleNamespace(status=status, filled=filled),
    )


class FakeIB:
    """ibkr.IBKR's methods. TWS keeps every placed order open across runs, and the clock moves
    on minutes_per_order as each order is placed."""

    def __init__(self, crash_after=None):
        self.account_id, self.close, self.rejects = "DU1234567", time(16), set()
        self.crash_after = crash_after
        self.cash_value, self.previous = 100_000.0, FRIDAY.date()
        self.now, self.minutes_per_order = MONDAY_3PM, 0
        self.held: dict[str, float] = {}
        self.open: list[tuple[str, int, str]] = []  # (symbol, signed shares, orderRef), as placed

    def account(self):
        return self.account_id

    def cash(self):
        return self.cash_value

    def positions(self, instruments):
        return dict(self.held)

    def pending(self, ref, instruments):
        symbols = {listing(s): s for s in instruments}
        return ibkr.pending_quantities([ib_trade(*o) for o in self.open], ref, symbols)

    def previous_session(self, instrument, today):
        return self.previous

    def session_close(self, instrument, today):
        return None if self.close is None else datetime.combine(today, self.close, NY)

    def what_if(self, instrument, order):
        return "insufficient margin" if order.symbol in self.rejects else None

    def place(self, instrument, order, ref):
        if len(self.open) == self.crash_after:
            raise ConnectionError("killed between submits")
        self.open.append((instrument.symbol, order.quantity, ref))
        self.now += timedelta(minutes=self.minutes_per_order)

    def disconnect(self):
        pass


def trade(fake, dry_run=False, target=TARGET, instruments=INSTRUMENTS, closes=CLOSE_FRAME):
    return ibkr.run(
        fake, "paper", target, instruments, closes, fake.now.date(), lambda: fake.now, dry_run
    )


def test_a_dry_run_plans_the_batch_and_places_nothing():
    fake = FakeIB()
    assert trade(fake, dry_run=True) == [Order("IEF", 392), Order("SPY", 117)]
    assert fake.open == []


def test_a_real_run_places_tagged_orders_and_a_second_run_places_none():
    fake = FakeIB()
    trade(fake)
    assert fake.open == FIRST_BATCH
    assert trade(fake) == []
    assert fake.open == FIRST_BATCH


@pytest.mark.parametrize("fills_today", [True, False], ids=["fill-day", "first-deployment"])
def test_a_rerun_after_a_crash_between_submits_places_only_the_rest(fills_today):
    fake = FakeIB(crash_after=1)
    target = dataclasses.replace(TARGET, fills_today=fills_today)
    with pytest.raises(ConnectionError):
        trade(fake, target=target)
    fake.crash_after = None
    trade(fake, target=target)
    assert fake.open == FIRST_BATCH


def test_sells_are_placed_before_buys():
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 200}  # 100,000 all in SPY
    trade(fake, target=dataclasses.replace(TARGET, weights=pd.Series({"IEF": 1.0})))
    assert fake.open == [("SPY", -200, REF), ("IEF", 980, REF)]


def test_off_a_fill_day_a_deployed_account_is_left_alone():
    fake = FakeIB()
    fake.held = {"SPY": 50}  # far from target, but no sleeve rebalances today
    assert trade(fake, target=dataclasses.replace(TARGET, fills_today=False)) == []
    assert fake.open == []


def test_off_a_fill_day_pending_sells_the_holding_cannot_cover_refuse():
    fake = FakeIB()
    fake.held, fake.open = {"SPY": 20}, [("SPY", -21, REF)]
    with pytest.raises(plan.Refused):
        trade(fake, target=dataclasses.replace(TARGET, fills_today=False))
    assert fake.open == [("SPY", -21, REF)]


@pytest.mark.parametrize(
    "hour, minute, close, refused",
    [
        (15, 44, time(16), False),
        (15, 45, time(16), True),
        (12, 44, time(13), False),  # early close: entry stops 15 minutes before 13:00
        (12, 45, time(13), True),
    ],
)
def test_a_run_from_the_cutoff_on_refuses(hour, minute, close, refused):
    fake = FakeIB()
    fake.close, fake.now = close, MONDAY_3PM.replace(hour=hour, minute=minute)
    if refused:
        with pytest.raises(plan.Refused):
            trade(fake)
        assert fake.open == []
    else:
        trade(fake)
        assert fake.open == FIRST_BATCH


def test_the_clock_is_read_again_before_each_order():
    fake = FakeIB()
    fake.now, fake.minutes_per_order = MONDAY_3PM.replace(minute=44), 1  # the first order: 15:45
    with pytest.raises(plan.Refused):
        trade(fake)
    assert fake.open == FIRST_BATCH[:1]


def test_no_order_is_placed_from_the_cutoff_on_however_long_a_read_takes():
    fake = FakeIB()
    fake.now = MONDAY_3PM.replace(minute=42)
    read, place, placed_at = fake.pending, fake.place, []

    def slow_read(*args):
        fake.now += timedelta(minutes=2)
        return read(*args)

    def timed_place(instrument, order, ref):
        placed_at.append(fake.now)
        place(instrument, order, ref)

    fake.pending, fake.place = slow_read, timed_place
    with contextlib.suppress(plan.Refused):
        trade(fake)
    assert [f"{at:%H:%M}" for at in placed_at if at >= MONDAY_3PM.replace(minute=45)] == []


def test_a_dry_run_whose_what_if_outlasts_the_cutoff_refuses():
    fake = FakeIB()
    fake.now = MONDAY_3PM.replace(minute=44)
    slow = fake.what_if

    def what_if_until_15_46(instrument, order):
        fake.now = MONDAY_3PM.replace(minute=46)
        return slow(instrument, order)

    fake.what_if = what_if_until_15_46
    with pytest.raises(plan.Refused):
        trade(fake, dry_run=True)


def test_the_earliest_cutoff_among_the_batch_instruments_applies():
    early_ief = {**INSTRUMENTS, "IEF": plan.Instrument("IEF", "NASDAQ", moc_cutoff=time(15, 30))}
    fake = FakeIB()
    fake.now = MONDAY_3PM.replace(minute=35)
    with pytest.raises(plan.Refused):
        trade(fake, instruments=early_ief)
    spy_only = dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.6}))
    trade(fake, instruments=early_ief, target=spy_only)  # IEF is not in this batch
    assert fake.open == [("SPY", 120, REF)]  # 60% of 100,000: the buffer binds only near 100%


@pytest.mark.parametrize(
    "unsafe",
    [
        lambda f: setattr(f, "account_id", "U1234567"),
        lambda f: setattr(f, "close", None),
        lambda f: f.rejects.add("SPY"),  # one whatIf fails, so none of the batch is placed
        lambda f: (setattr(f, "cash_value", -50_000.0), f.held.update(SPY=100)),  # NAV 0
        lambda f: f.held.update(TSLA=5),
        lambda f: f.open.append(("SPY", 5, "")),  # TWS can drop orderRef after a restart
        lambda f: f.open.append(("IEF", -7, "strats-paper-2026-11-27")),
    ],
    ids=[
        "live-account",
        "holiday",
        "what-if-fails",
        "nav-not-positive",
        "holding-outside-instruments",
        "order-without-ref",
        "order-from-another-day",
    ],
)
def test_unsafe_runs_refuse_and_place_nothing(unsafe):
    fake = FakeIB()
    unsafe(fake)
    before = list(fake.open)
    with pytest.raises(plan.Refused):
        trade(fake)
    assert fake.open == before


WEDNESDAY = CLOSES[-2]


@pytest.mark.parametrize(
    "target, closes",
    [
        (dataclasses.replace(TARGET, as_of=WEDNESDAY), CLOSE_FRAME),
        (TARGET, CLOSE_FRAME.set_axis([WEDNESDAY])),
    ],
    ids=["sleeve-data", "instrument-closes"],
)
def test_data_that_ends_before_the_previous_session_refuses(target, closes):
    # Friday was the last session. Data that a Yahoo lag left at Wednesday would fire Wednesday's
    # fill day a second time on Monday.
    fake = FakeIB()
    with pytest.raises(plan.Refused):
        trade(fake, target=target, closes=closes)
    assert fake.open == []


def test_pending_counts_unfilled_shares_of_live_orders_tagged_today():
    trades = [
        ib_trade("SPY", 120, REF),
        ib_trade("IEF", -50, REF, filled=10),
        ib_trade("IEF", -7, REF, status="Cancelled"),
        ib_trade("SPY", 5, "", status="Filled"),  # done orders are history, whatever their ref
    ]
    symbols = {listing("SPY"): "SPY", listing("IEF"): "IEF"}
    assert ibkr.pending_quantities(trades, REF, symbols) == {"SPY": 120, "IEF": -40}
    for ref in ("", "strats-paper-2026-11-27", "strats-live-2026-11-30"):
        with pytest.raises(plan.Refused):
            ibkr.pending_quantities([*trades, ib_trade("SPY", 9, ref)], REF, symbols)
    with pytest.raises(plan.Refused):  # a buy and a sell on one symbol do not net
        ibkr.pending_quantities([*trades, ib_trade("SPY", -60, REF)], REF, symbols)


def test_pending_sells_count_gross_so_sells_never_exceed_holdings():
    fake = FakeIB()
    fake.held, fake.open = {"SPY": 100}, [("SPY", 20, REF), ("SPY", -60, REF)]
    with pytest.raises(plan.Refused):  # nets to -40, so selling 60 more would sell 120 of 100
        trade(fake, target=dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.0})))
    assert fake.open == [("SPY", 20, REF), ("SPY", -60, REF)]


def test_orders_reach_ibkr_as_tagged_market_on_close_day_orders():
    assert ibkr.moc_order_fields(Order("SPY", -20), REF, "DU1") == {
        "action": "SELL",
        "totalQuantity": 20,
        "orderType": "MOC",
        "tif": "DAY",
        "orderRef": REF,
        "account": "DU1",
    }


def write_trade_config(root, sleeves, symbols):
    """portfolios/paper.toml with these sleeve shares, and instruments.toml with these symbols."""
    (root / "portfolios").mkdir()
    (root / "portfolios" / "paper.toml").write_text(
        "[sleeves]\n" + "".join(f'"{s}" = {share}\n' for s, share in sleeves.items())
    )
    (root / "instruments.toml").write_text(
        "".join(f'["{s}"]\nprimary_exchange = "ARCA"\n' for s in symbols)
    )


def strats_trade(monkeypatch, fake, load, at=MONDAY_3PM, dry_run=False):
    """`strats trade --portfolio paper` on fake, with data.load as load and the clock stopped at
    at, so the result never depends on when the test runs."""
    monkeypatch.setattr(data, "load", load)
    monkeypatch.setattr(ibkr, "IBKR", lambda: fake)
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=at.astimezone))
    return cli.main(["trade", "--portfolio", "paper", *["--dry-run"] * dry_run])


def test_trade_command_sends_gated_sleeves_to_the_broker(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"good": 0.5, "lag0": 0.5}, ["SPY", "IEF"])
    good = strategy(id="good")
    good.weights = lambda prices: pd.DataFrame({"SPY": 1.0}, index=prices.index)
    lag0 = strategy(signal_lag=0, id="lag0")
    monkeypatch.setattr(cli, "discover", lambda: {"good": good, "lag0": lag0})
    monkeypatch.setattr(gates, "validated", lambda strategy: (2, strategy))

    def load(symbols, start, end):
        days = pd.date_range(end=FRIDAY, periods=5)
        return pd.DataFrame({s: PRICES[s] for s in symbols}, index=days)

    fake = FakeIB()
    assert strats_trade(monkeypatch, fake, load, dry_run=True) == 0
    assert fake.open == []
    assert "lag0: not traded" in capsys.readouterr().out
    assert strats_trade(monkeypatch, fake, load) == 0
    assert fake.open == [("SPY", 100, REF)]  # 0.5 of 100,000 at 500
    fake.account_id = "U1234567"
    assert strats_trade(monkeypatch, fake, load) == 2


def test_a_sleeve_with_one_close_refuses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"good": 1.0}, ["SPY", "IEF"])
    good = strategy(id="good")
    good.weights = lambda prices: pd.DataFrame({"SPY": 1.0}, index=prices.index)
    monkeypatch.setattr(cli, "discover", lambda: {"good": good})
    monkeypatch.setattr(gates, "validated", lambda strategy: (2, strategy))
    fake = FakeIB()
    assert strats_trade(monkeypatch, fake, lambda symbols, start, end: CLOSE_FRAME) == 2
    assert fake.open == []


def test_a_run_across_new_york_midnight_refuses(tmp_path, monkeypatch):
    """The run reads its date at 23:59 Monday, then every clock, data.load's too, says Tuesday."""
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"good": 1.0}, ["SPY", "IEF"])
    good = strategy(id="good")
    good.weights = lambda prices: pd.DataFrame({"SPY": 1.0}, index=prices.index)
    monkeypatch.setattr(cli, "discover", lambda: {"good": good})
    monkeypatch.setattr(gates, "validated", lambda strategy: (2, strategy))
    days = CLOSES.append(pd.DatetimeIndex([MONDAY_3PM.date()]))
    frame = pd.DataFrame([PRICES] * len(days), index=days)

    def load(symbols, start, end):  # data.load, whose yesterday is Monday by now
        last = min(pd.Timestamp(end), days[-1]) if end else days[-1]
        return frame.loc[start and pd.Timestamp(start) : last, list(symbols)]

    clock = iter([MONDAY_3PM.replace(hour=23, minute=59)])
    tuesday = datetime(2026, 12, 1, 0, 1, tzinfo=NY)
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=lambda tz: next(clock, tuesday)))
    monkeypatch.setattr(data, "load", load)
    fake = FakeIB()
    fake.previous = MONDAY_3PM.date()  # Tuesday's previous session
    monkeypatch.setattr(ibkr, "IBKR", lambda: fake)
    assert cli.main(["trade", "--portfolio", "paper"]) == 2
    assert fake.open == []


def test_no_eligible_sleeve_never_trades_so_holdings_are_not_sold():
    target = plan.target([])
    assert plan.should_trade(target, {"SPY": 10}) is False
    assert plan.should_trade(target, {}) is False


def contract_details(zone):
    """ib_async ContractDetails with today's 09:30-16:00 session, parsed in zone like the real
    liquidSessions(), which raises on an empty zone."""

    def liquid_sessions():
        tz = ZoneInfo(zone)
        day = MONDAY_3PM.date()
        start, end = datetime.combine(day, time(9, 30), tz), datetime.combine(day, time(16), tz)
        return [types.SimpleNamespace(start=start, end=end)]

    return types.SimpleNamespace(timeZoneId=zone, liquidSessions=liquid_sessions)


def listing(symbol, sec_type="STK", currency="USD"):
    """A stand-in conId: the fake TWS lists each symbol once per secType and currency."""
    return f"{symbol}-{sec_type}-{currency}"


def ib_position(symbol, shares, account="DU1", currency="USD", sec_type="STK", con_id=None):
    """An ib_async Position as reqPositions returns it."""
    contract = types.SimpleNamespace(
        symbol=symbol,
        secType=sec_type,
        currency=currency,
        conId=con_id or listing(symbol, sec_type, currency),
    )
    return types.SimpleNamespace(account=account, contract=contract, position=shares)


def cash_value(value, currency="USD"):
    """An ib_async AccountValue for TotalCashValue, as accountSummary returns it."""
    return types.SimpleNamespace(tag="TotalCashValue", value=value, currency=currency)


def cash_balance(value, currency="USD"):
    """An ib_async AccountValue for one currency's CashBalance, as accountValues returns it."""
    return types.SimpleNamespace(tag="CashBalance", value=value, currency=currency)


class Event(list):
    """eventkit's Event as IBKR uses it: += connects a handler."""

    def __iadd__(self, handler):
        self.append(handler)
        return self


class FakeTWS:
    """The ib_async.IB calls IBKR makes, answered from fields a test sets. A placed order stays
    live in reqAllOpenOrders, unfilled, as TWS holds a market-on-close order until the close."""

    def __init__(self):
        self.errorEvent = Event()
        self.client_id = None  # the clientId connected now
        self.sync_errors: list[str] = []  # startup requests that timed out
        self.accounts = ["DU1"]  # managedAccounts()
        self.summary = [cash_value("100000")]  # accountSummary()
        self.trades: list = []  # reqAllOpenOrders(): every placed order
        self.what_ifs: list = []  # (contract, order) of each whatIfOrder call
        self.cache: list = []  # IB.positions(): the startup sync's copy
        self.live: list = []  # IB.reqPositions(): what TWS holds now
        self.state = types.SimpleNamespace(
            status="PreSubmitted",
            warningText="",
            initMarginAfter="5000.0",
            equityWithLoanAfter="100000.0",
        )
        self.details = [contract_details("US/Eastern")]
        self.sessions = ["20261125", "20261127", "20261130"]  # refDates; Thanksgiving closed
        self.status = "Submitted"  # where a placed order settles after PendingSubmit
        self.trade = None
        self.executions: list = []  # IB.fills(): the connect sync's Fills, reports applied

    def connect(self, host, port, clientId, timeout=4, raiseSyncErrors=False):
        if clientId == self.client_id:
            # TWS sends error 326 and drops the socket, so ib_async 2.1.0 times out waiting for
            # the API to start.
            for handler in self.errorEvent:
                handler(-1, 326, "Unable to connect as the client id is already in use.", None)
            raise TimeoutError
        if raiseSyncErrors and self.sync_errors:
            raise ConnectionError(self.sync_errors)
        self.client_id = clientId
        for t in self.trades:  # a new connection's sync reports the contract TWS resolved
            c = t.contract
            t.contract = types.SimpleNamespace(
                **{**vars(c), "conId": listing(c.symbol, c.secType, c.currency)}
            )

    def managedAccounts(self):
        return self.accounts

    def accountSummary(self, account=""):
        return self.summary

    def accountValues(self, account=""):
        return getattr(self, "values", [cash_balance("100000")])

    def reqAllOpenOrders(self):
        return self.trades

    def fills(self):
        return self.executions

    def reqExecutions(self, execFilter=None):
        # ib_async 2.1.0 returns new Fills for executions it has seen, and their commission
        # reports go to the first copies, so these keep the empty report each Fill starts with.
        empty = types.SimpleNamespace(execId="", commission=0.0, currency="")
        return [
            types.SimpleNamespace(**{**vars(f), "commissionReport": empty}) for f in self.executions
        ]

    def disconnect(self):
        self.client_id = None

    def positions(self, account=""):
        return self.cache

    def reqPositions(self):
        return self.live

    def whatIfOrder(self, contract, order):
        self.what_ifs.append((contract, order))
        return self.state

    def reqContractDetails(self, contract):
        conId = listing(contract.symbol, contract.secType, contract.currency)
        resolved = types.SimpleNamespace(**vars(contract), conId=conId)
        return [types.SimpleNamespace(**vars(d), contract=resolved) for d in self.details]

    def reqHistoricalSchedule(self, contract, numDays, endDateTime="", useRTH=True):
        sessions = [types.SimpleNamespace(refDate=d) for d in self.sessions]
        return types.SimpleNamespace(sessions=sessions)

    def placeOrder(self, contract, order):
        status = getattr(self, "first_status", "PendingSubmit")
        # ib_async keeps the contract placeOrder was given on this connection's trades.
        self.trade = types.SimpleNamespace(
            contract=types.SimpleNamespace(**{"conId": 0, **vars(contract)}),
            order=order,
            orderStatus=types.SimpleNamespace(status=status, filled=0),
        )
        self.trades.append(self.trade)
        return self.trade

    def waitOnUpdate(self, timeout=0):
        self.trade.orderStatus.status = self.status
        return True


def test_a_startup_sync_that_timed_out_does_not_connect(tws):
    tws.sync_errors = ["positions request timed out"]
    with pytest.raises(plan.Refused):
        ibkr.IBKR()


@pytest.mark.parametrize(
    "failure", [TimeoutError, ConnectionRefusedError, OSError], ids=["no-326", "no-tws", "no-route"]
)
def test_a_connect_that_fails_refuses(tws, monkeypatch, failure):
    """TWS can drop a second clientId's socket without error 326, and ib_async then times out."""

    def connect(*args, **kwargs):
        raise failure()

    monkeypatch.setattr(tws, "connect", connect)
    with pytest.raises(plan.Refused):
        ibkr.IBKR()


def test_a_second_run_cannot_connect_while_one_is_connected(tws, monkeypatch):
    """TWS takes one connection per clientId, so two runs never plan from one snapshot."""
    first = ibkr.IBKR()
    monkeypatch.setenv("STRATS_IB_CLIENT_ID", "2")  # no override lets a second run in
    with pytest.raises(plan.Refused):
        ibkr.IBKR()
    first.disconnect()
    ibkr.IBKR()


def test_positions_come_from_tws_now_not_the_startup_cache(tws):
    tws.live = [ib_position("SPY", 10), ib_position("IEF", 5, "DU2"), ib_position("IEF", 0)]
    assert ibkr.IBKR().positions(INSTRUMENTS) == {"SPY": 10}


@pytest.mark.parametrize(
    "held",
    [
        ib_position("SPY", 20, currency="CAD"),
        ib_position("SPY", 20, sec_type="OPT"),
        ib_position("SPY", 20, con_id=222),  # a USD stock too, but not the listing SPY names
    ],
    ids=["cad", "option", "other-listing"],
)
def test_a_holding_named_like_an_instrument_but_another_contract_refuses(tws, held):
    tws.live = [held]
    target = dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.0}))
    with pytest.raises(plan.Refused):  # not the USD stock instruments.toml names, so not held
        ibkr.run(
            ibkr.IBKR(),
            "paper",
            target,
            INSTRUMENTS,
            CLOSE_FRAME,
            MONDAY,
            lambda: MONDAY_3PM,
            False,
        )
    assert tws.trades == []


def test_a_tagged_order_on_another_listing_refuses(tws):
    tws.trades = [ib_trade("SPY", 117, REF, currency="CAD")]  # not the SPY instruments.toml names
    with pytest.raises(plan.Refused):  # rather than count as the USD SPY buy and skip it
        ibkr.run(
            ibkr.IBKR(),
            "paper",
            TARGET,
            INSTRUMENTS,
            CLOSE_FRAME,
            MONDAY,
            lambda: MONDAY_3PM,
            False,
        )
    assert len(tws.trades) == 1


@pytest.mark.parametrize("accounts", [[], ["DU1", "DU2"]], ids=["none", "two"])
def test_a_login_without_exactly_one_account_refuses(tws, accounts):
    tws.accounts = accounts
    with pytest.raises(plan.Refused):
        ibkr.IBKR()


@pytest.mark.parametrize(
    "summary",
    [[cash_value("5000", "CAD")], [cash_value("5000"), cash_value("5000", "EUR")], []],
    ids=["cad", "two-currencies", "none"],
)
def test_cash_is_one_usd_total_or_refuses(tws, summary):
    broker = ibkr.IBKR()
    assert broker.cash() == 100_000.0
    tws.summary = summary
    with pytest.raises(plan.Refused):
        broker.cash()


def test_ibkr_places_tagged_moc_orders_and_a_rerun_after_sells_places_none(tws):
    tws.live, tws.summary = [ib_position("SPY", 200)], [cash_value("0")]  # 100,000 all in SPY
    target = dataclasses.replace(TARGET, weights=pd.Series({"IEF": 1.0}))
    runs = []
    for _ in range(2):  # each `strats trade` connects anew
        broker = ibkr.IBKR()
        runs.append(
            ibkr.run(
                broker, "paper", target, INSTRUMENTS, CLOSE_FRAME, MONDAY, lambda: MONDAY_3PM, False
            )
        )
        broker.disconnect()
    assert runs == [[Order("SPY", -200), Order("IEF", 980)], []]
    assert broker.pending(REF, INSTRUMENTS) == {"SPY": -200, "IEF": 980}
    sent = [(t.contract.symbol, t.contract.currency, vars(t.order)) for t in tws.trades]
    moc = {"orderType": "MOC", "tif": "DAY", "orderRef": REF, "account": "DU1"}
    assert sent == [
        ("SPY", "USD", {"action": "SELL", "totalQuantity": 200, **moc}),
        ("IEF", "USD", {"action": "BUY", "totalQuantity": 980, **moc}),
    ]
    # whatIf vetted the same contracts and orders, untagged.
    vetted = [(c.symbol, o.action, o.totalQuantity, o.orderRef) for c, o in tws.what_ifs]
    assert vetted == [("SPY", "SELL", 200, ""), ("IEF", "BUY", 980, "")]


@pytest.mark.parametrize(
    "field, value",
    [
        ("warningText", "order would exceed the position limit"),
        ("status", ""),
        ("status", "Inactive"),
        ("initMarginAfter", str(sys.float_info.max)),  # IBKR's unset double
        ("initMarginAfter", ""),
        ("initMarginAfter", None),
        ("equityWithLoanAfter", "nan"),
        ("initMarginAfter", "100000.5"),  # more margin than equity
    ],
)
def test_what_if_clears_only_a_complete_answer_within_equity(tws, field, value):
    broker = ibkr.IBKR()
    assert broker.what_if(INSTRUMENTS["SPY"], Order("SPY", 10)) is None
    setattr(tws.state, field, value)
    assert broker.what_if(INSTRUMENTS["SPY"], Order("SPY", 10))


def test_sessions_come_from_the_contract_calendar(tws):
    broker = ibkr.IBKR()
    today = MONDAY_3PM.date()
    assert broker.session_close(INSTRUMENTS["SPY"], today) == MONDAY_3PM.replace(hour=16)
    assert broker.previous_session(INSTRUMENTS["SPY"], today) == date(2026, 11, 27)
    tws.sessions = ["20261130"]
    with pytest.raises(plan.Refused):
        broker.previous_session(INSTRUMENTS["SPY"], today)


@pytest.mark.parametrize("zones", [[], ["US/Eastern", "US/Eastern"], [""]], ids=["0", "2", "no-tz"])
def test_contract_details_that_are_not_one_zoned_contract_refuse(tws, zones):
    tws.details = [contract_details(z) for z in zones]
    with pytest.raises(plan.Refused):
        ibkr.IBKR().session_close(INSTRUMENTS["SPY"], MONDAY_3PM.date())


@pytest.mark.parametrize(
    "status, accepted",
    [
        ("Submitted", True),
        ("PreSubmitted", True),
        ("ApiPending", False),
        ("ValidationError", False),
        ("Cancelled", False),
    ],
)
def test_place_returns_only_once_tws_holds_the_order(tws, status, accepted):
    tws.status = status
    broker = ibkr.IBKR()
    if accepted:
        broker.place(INSTRUMENTS["SPY"], Order("SPY", 10), REF)
    else:
        with pytest.raises(RuntimeError):
            broker.place(INSTRUMENTS["SPY"], Order("SPY", 10), REF)


def test_a_row_a_strategy_emits_a_bar_late_still_fills_once():
    """A 05-28 row that yesterday's run did not have fills on the next run, and only that run."""
    days = pd.DatetimeIndex(["2027-05-27", "2027-05-28", "2027-06-01"])
    april = {"SPY": 0.6, "IEF": 0.0}
    may = {"SPY": 0.0, "IEF": 0.6}
    weights = pd.DataFrame([april, may], index=pd.DatetimeIndex(["2027-04-30", "2027-05-28"]))
    before = weights.loc[:"2027-04-30"]  # through 05-28, the 05-28 row was not yet known
    late = plan.target([(1.0, ("SPY", "IEF"), weights, days, before)])
    assert late.fills_today and late.weights["IEF"] == 0.6

    next_day = days.append(pd.DatetimeIndex(["2027-06-02"]))
    again = plan.target([(1.0, ("SPY", "IEF"), weights, next_day, weights)])
    assert not again.fills_today


def gtaa_through_memorial_day(tmp_path, monkeypatch) -> pd.DataFrame:
    """GTAA as the one gated sleeve, and its closes through 2027-06-01 with Memorial Day 05-31
    closed. Every month ends above its 10-month average but May, whose row is all cash."""
    days = pd.bdate_range("2026-06-01", "2027-06-01").difference(pd.DatetimeIndex(["2027-05-31"]))
    closes = pd.Series(range(100, 100 + len(days)), index=days, dtype=float)
    closes["2027-05-28"] = 100.0
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"faber-gtaa": 1.0}, faber_gtaa.SPEC.universe)
    monkeypatch.setattr(cli, "discover", lambda: {"faber-gtaa": faber_gtaa})
    monkeypatch.setattr(gates, "validated", lambda strategy: (2, strategy))
    return pd.DataFrame({s: closes for s in faber_gtaa.SPEC.universe})


def test_gtaa_sells_a_holiday_month_end_at_the_close_the_backtest_does(tmp_path, monkeypatch):
    """Memorial Day 2027-05-31 ends May, so May's last close is 05-28, and backtest.run fills
    May's row at the next price row, 06-01. The 06-01 run must place it and the 06-02 run none."""
    frame = gtaa_through_memorial_day(tmp_path, monkeypatch)

    def through(day):
        return lambda symbols, start, end: frame.loc[: pd.Timestamp(day), list(symbols)]

    placed = {}
    for today, previous in [
        (date(2027, 6, 1), date(2027, 5, 28)),
        (date(2027, 6, 2), date(2027, 6, 1)),
    ]:
        fake = FakeIB()
        fake.held, fake.previous = {"SPY": 20}, previous  # deployed, so only a fill day trades
        at = datetime.combine(today, time(15), NY)
        assert strats_trade(monkeypatch, fake, through(previous), at) == 0
        placed[today] = fake.open
    assert placed == {
        date(2027, 6, 1): [("SPY", -20, "strats-paper-2027-06-01")],
        date(2027, 6, 2): [],
    }


@pytest.mark.parametrize("held, code", [({}, 2), ({"SPY": 20}, 0)], ids=["undeployed", "deployed"])
def test_a_run_from_a_holiday_across_midnight_is_the_holidays_run(
    tmp_path, monkeypatch, held, code
):
    """The run reads Memorial Day 2027-05-31 at 23:59, then every clock reads 06-01 00:01. Both
    days' previous session is 05-28, so the data is fresh for either. GTAA learns May ended only
    from a 06-01 session, so planning as of 05-31 and ordering as of 06-01 buys all five on
    April's weights, or skips May's sale. The whole run is the holiday's, which places nothing."""
    frame = gtaa_through_memorial_day(tmp_path, monkeypatch)

    def load(symbols, start, end):
        return frame.loc[start and pd.Timestamp(start) : pd.Timestamp(end), list(symbols)]

    clock = iter([datetime(2027, 5, 31, 23, 59, tzinfo=NY)])
    tuesday = datetime(2027, 6, 1, 0, 1, tzinfo=NY)
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=lambda tz: next(clock, tuesday)))
    monkeypatch.setattr(data, "load", load)
    fake = FakeIB()
    fake.held, fake.previous = held, date(2027, 5, 28)
    fake.session_close = lambda instrument, today: (
        None if today == date(2027, 5, 31) else datetime.combine(today, time(16), NY)
    )
    monkeypatch.setattr(ibkr, "IBKR", lambda: fake)
    assert cli.main(["trade", "--portfolio", "paper"]) == code
    assert fake.open == []


def test_a_clock_on_another_day_than_the_runs_places_nothing():
    """Monday 15:00 is before Tuesday's cutoff, but it is not Tuesday."""
    fake = FakeIB()
    tuesday = date(2026, 12, 1)
    with pytest.raises(plan.Refused):
        ibkr.run(fake, "paper", TARGET, INSTRUMENTS, CLOSE_FRAME, tuesday, lambda: fake.now, False)
    assert fake.open == []


def test_a_transient_validation_error_is_waited_out(tws):
    """Warning 399 before 09:30 marks the order ValidationError while it stays live, then TWS
    reports PreSubmitted."""
    tws.first_status = "ValidationError"
    tws.status = "PreSubmitted"
    ibkr.IBKR().place(INSTRUMENTS["SPY"], Order("SPY", 10), REF)


def test_the_plan_is_the_same_under_every_hash_seed():
    """A rerun is a new process, and a plan that changed with set order would refuse its own
    pending orders. 0.2 of 76,380 at 37.24 sits near a whole share of DBC."""
    script = (
        "import pandas as pd; from strats.execution import plan\n"
        "p = pd.Series({'SPY': 715.98, 'IEF': 109.41, 'EFA': 84.41, 'VNQ': 92.54, 'DBC': 37.24})\n"
        "print(plan.orders(pd.Series(0.2, index=p.index), 76380.0, {}, {}, p))\n"
    )
    plans = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(4)
    }
    assert len(plans) == 1, plans


def test_a_pending_sell_cancelled_before_the_buys_go_in_refuses():
    """Today's buys spend the proceeds of a pending sell, so a sell TWS cancels during preflight
    leaves them unfunded."""
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 200}
    fake.open = [("SPY", -200, REF)]
    check = fake.what_if

    def cancel_the_sell(instrument, order):
        fake.open = []
        return check(instrument, order)

    fake.what_if = cancel_the_sell
    with pytest.raises(plan.Refused):
        trade(fake, target=dataclasses.replace(TARGET, weights=pd.Series({"IEF": 1.0})))
    assert fake.open == []


def test_a_dry_run_on_another_day_than_the_runs_refuses():
    fake = FakeIB()
    tuesday = date(2026, 12, 1)
    with pytest.raises(plan.Refused):
        ibkr.run(fake, "paper", TARGET, INSTRUMENTS, CLOSE_FRAME, tuesday, lambda: fake.now, True)


@pytest.mark.parametrize("status", ["PendingSubmit", "PendingCancel", "ApiPending"])
def test_an_order_tws_has_not_accepted_or_is_cancelling_refuses(status):
    """Only an order TWS holds for the close funds or fills the plan."""
    symbols = {listing("SPY"): "SPY"}
    with pytest.raises(plan.Refused):
        ibkr.pending_quantities([ib_trade("SPY", -200, REF, status=status)], REF, symbols)


def test_a_sell_cancelled_while_the_batch_goes_in_stops_the_buys_it_funds():
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 100, "IEF": 500}  # 50,000 each
    place = fake.place

    def cancel_the_first_sell_on_the_second(instrument, order, ref):
        place(instrument, order, ref)
        if len(fake.open) == 2:
            del fake.open[0]

    fake.place = cancel_the_first_sell_on_the_second
    target = dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.0, "IEF": 0.0, "EFA": 0.98}))
    instruments = {**INSTRUMENTS, "EFA": plan.Instrument("EFA", "ARCA")}
    closes = pd.DataFrame([{**PRICES, "EFA": 100.0}], index=[FRIDAY])
    with pytest.raises(plan.Refused):
        trade(
            fake,
            target=dataclasses.replace(target, universe=frozenset(instruments)),
            instruments=instruments,
            closes=closes,
        )
    assert [s for s, q, _ in fake.open if q > 0] == []


def test_the_plan_does_not_depend_on_the_order_sleeves_are_listed():
    first = plan.sleeves({"sleeves": {"a": 0.01, "b": 0.02, "c": 0.29}})
    second = plan.sleeves({"sleeves": {"a": 0.01, "c": 0.29, "b": 0.02}})
    assert first == second


def test_cash_in_another_currency_does_not_buy_usd_shares(tws):
    """TotalCashValue is the base-currency sum of every currency's cash; only USD buys ETFs."""
    tws.values = [cash_balance("0"), cash_balance("92000", "EUR"), cash_balance("100000", "BASE")]
    assert ibkr.IBKR().cash() == 0.0
    tws.values = [cash_balance("92000", "EUR")]
    with pytest.raises(plan.Refused):
        ibkr.IBKR().cash()


def test_nothing_slow_runs_between_the_clock_and_an_order(tws):
    """Any TWS request after the clock check can take seconds and let an order in past the
    cutoff, so the clock is the last thing read before each placeOrder."""
    tws.live, tws.summary = [ib_position("SPY", 200)], [cash_value("0")]
    calls = []
    for name in ("reqContractDetails", "reqAllOpenOrders", "whatIfOrder", "placeOrder"):
        method = getattr(tws, name)
        setattr(tws, name, lambda *a, _m=method, _n=name: (calls.append(_n), _m(*a))[1])

    def now():
        calls.append("now")
        return MONDAY_3PM

    target = dataclasses.replace(TARGET, weights=pd.Series({"IEF": 1.0}))
    ibkr.run(ibkr.IBKR(), "paper", target, INSTRUMENTS, CLOSE_FRAME, MONDAY, now, False)
    before = [calls[i - 1] for i, c in enumerate(calls) if c == "placeOrder"]
    assert before == ["now", "now"], calls


def test_whatif_vets_the_contract_the_order_goes_to(tws):
    """Contract details name the listing exchange; the order still routes SMART, by conId."""
    details = tws.reqContractDetails

    def listed_on_arca(contract):
        return [
            types.SimpleNamespace(
                **{
                    **vars(d),
                    "contract": types.SimpleNamespace(**{**vars(d.contract), "exchange": "ARCA"}),
                }
            )
            for d in details(contract)
        ]

    tws.reqContractDetails = listed_on_arca
    ibkr.run(
        ibkr.IBKR(), "paper", TARGET, INSTRUMENTS, CLOSE_FRAME, MONDAY, lambda: MONDAY_3PM, False
    )
    vetted = [(c.symbol, c.exchange, getattr(c, "conId", 0)) for c, _ in tws.what_ifs]
    sent = [(t.contract.symbol, t.contract.exchange, t.contract.conId) for t in tws.trades]
    assert sent == vetted
    assert {e for _, e, _ in sent} == {"SMART"}


def test_a_dry_run_whose_funding_sell_was_cancelled_during_whatif_refuses():
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 200}
    fake.open = [("SPY", -200, REF)]
    check = fake.what_if

    def cancel_the_sell(instrument, order):
        fake.open = []
        return check(instrument, order)

    fake.what_if = cancel_the_sell
    with pytest.raises(plan.Refused):
        trade(
            fake, dry_run=True, target=dataclasses.replace(TARGET, weights=pd.Series({"IEF": 1.0}))
        )


def test_a_refusal_mid_batch_names_the_orders_already_placed():
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 100, "IEF": 500}
    read = fake.pending

    def unsettled_after_two(ref, instruments):
        if len(fake.open) == 2:
            raise plan.Refused("orders TWS does not hold for the close: ['SELL IEF PendingCancel']")
        return read(ref, instruments)

    fake.pending = unsettled_after_two
    target = dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.0, "IEF": 0.0, "EFA": 0.98}))
    instruments = {**INSTRUMENTS, "EFA": plan.Instrument("EFA", "ARCA")}
    closes = pd.DataFrame([{**PRICES, "EFA": 100.0}], index=[FRIDAY])
    with pytest.raises(plan.Refused) as refused:
        trade(
            fake,
            target=dataclasses.replace(target, universe=frozenset(instruments)),
            instruments=instruments,
            closes=closes,
        )
    assert "Order(symbol='IEF', quantity=-500)" in str(refused.value)
    assert "Order(symbol='SPY', quantity=-100)" in str(refused.value)


def test_cash_reads_the_ledger_prefixed_tag_new_tws_logins_send(tws):
    tws.values = [types.SimpleNamespace(tag="$LEDGER-CashBalance", value="100000", currency="USD")]
    assert ibkr.IBKR().cash() == 100_000.0


def test_cash_from_an_account_that_is_resetting_refuses(tws):
    """IBKR: values sent while AccountReady is false can be stale."""
    ready = types.SimpleNamespace(tag="AccountReady", value="false", currency="")
    tws.values = [cash_balance("100000"), ready]
    with pytest.raises(plan.Refused):
        ibkr.IBKR().cash()


def test_a_daily_rebalance_leaves_a_monthly_sleeve_to_drift():
    # The monthly sleeve's 60% SPY row is from 11-25, filled then; the daily sleeve has a new row.
    monthly = book({"2026-11-25": {"SPY": 1.0}}, 0.6, universe=("SPY",))
    daily = book({"2026-11-25": {"IEF": 1.0}, "2026-11-27": {"IEF": 0.5}}, 0.4, universe=("IEF",))
    target = plan.target([monthly, daily])
    assert target.fills_today and target.idle == (frozenset({"SPY"}),)
    # SPY rose to 66% of NAV since its fill. Only IEF trades: 400 held, 200 wanted.
    held = {"SPY": 132, "IEF": 400}  # 66,000 + 40,000 = 106,000 NAV with no cash
    weights = plan.hold(target, held, PRICES, 106_000)
    assert weights["SPY"] == pytest.approx(66_000 / 106_000)
    assert plan.orders(weights, 106_000, held, {}, PRICES) == [Order("IEF", -188)]
    # Before its first fill the monthly sleeve takes its row, any day.
    assert plan.should_trade(dataclasses.replace(target, fills_today=False), {"IEF": 400})
    assert plan.hold(target, {"IEF": 400}, PRICES, 100_000)["SPY"] == 0.6


def test_sleeves_that_share_a_symbol_are_never_idle():
    monthly = book({"2026-11-25": {"SPY": 1.0}}, 0.5)
    daily = book({"2026-11-25": {"IEF": 1.0}, "2026-11-27": {"SPY": 1.0}}, 0.5)
    target = plan.target([monthly, daily])
    assert target.idle == () and target.weights["SPY"] == 1.0


def test_an_idle_sleeve_in_cash_is_deployed_and_triggers_no_trade():
    # Monthly sleeve all cash since 11-25; the other sleeve has no new row either.
    cash = book({"2026-11-25": {"SPY": 0.0}}, 0.5, universe=("SPY",))
    quiet = book({"2026-11-25": {"IEF": 1.0}}, 0.5, universe=("IEF",))
    target = plan.target([cash, quiet])
    assert not target.fills_today and len(target.idle) == 2
    assert plan.should_trade(target, {"IEF": 500}) is False
    assert plan.should_trade(target, {}) is True  # IEF's row is not deployed yet


def test_run_plans_from_held_weights_so_an_idle_sleeve_keeps_its_drift():
    monthly = book({"2026-11-25": {"SPY": 1.0}}, 0.6, universe=("SPY",))
    daily = book({"2026-11-25": {"IEF": 1.0}, "2026-11-27": {"IEF": 0.5}}, 0.4, universe=("IEF",))
    fake = FakeIB()
    fake.cash_value, fake.held = 0.0, {"SPY": 132, "IEF": 400}  # SPY drifted to 66% of 106,000
    assert trade(fake, target=plan.target([monthly, daily])) == [Order("IEF", -188)]


def test_a_sleeve_that_loses_its_gate_is_held_not_sold():
    daily = book({"2026-11-25": {"IEF": 1.0}, "2026-11-27": {"IEF": 1.0}}, 0.2, universe=("IEF",))
    fake = FakeIB()
    fake.cash_value, fake.held = 20_000.0, {"SPY": 120, "IEF": 200}  # SPY is the benched sleeve's
    benched = plan.target([daily], benched=[("SPY", "EFA")])
    assert Order("SPY", -120) not in trade(fake, target=benched, dry_run=True)
    # One that shares a symbol with a traded sleeve cannot be told apart, so it still sells.
    shared = plan.target([daily], benched=[("SPY", "IEF")])
    assert Order("SPY", -120) in trade(fake, target=shared, dry_run=True)
