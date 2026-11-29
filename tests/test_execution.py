import dataclasses
import sys
import tomllib
import types
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pytest

from strats import cli, data, gates
from strats.execution import ibkr, plan
from strats.execution.plan import Order
from strats.spec import Spec

PRICES = {"SPY": 500.0, "IEF": 100.0}
CLOSES = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-27"])  # Thanksgiving skipped
FRIDAY = CLOSES[-1]


def book(rows: dict[str, dict[str, float]], share=1.0, universe=("SPY", "IEF"), closes=CLOSES):
    weights = pd.DataFrame.from_dict(rows, orient="index")
    weights.index = pd.DatetimeIndex(weights.index)
    return share, universe, weights, closes


def strategy(signal_lag=1):
    spec = Spec(
        id="dummy",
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


def test_a_sell_never_needs_a_pending_buy_to_fill():
    # A run today left a 120 SPY buy pending, then the target fell to 30% (60 SPY).
    with pytest.raises(plan.Refused):
        plan.orders({"SPY": 0.3}, 100_000, {}, {"SPY": 120}, PRICES)  # sells 60 not yet owned
    # Holding 100, selling 60 leaves 40 even if the pending 20 never fills.
    assert plan.orders({"SPY": 0.3}, 100_000, {"SPY": 100}, {"SPY": 20}, PRICES) == [
        Order("SPY", -60)
    ]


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
    registry = {"good": strategy(), "lag0": strategy(signal_lag=0), "gate1": strategy()}
    gate = {id(registry["gate1"]): 1}
    sleeves = [plan.Sleeve(s, 0.2) for s in ("good", "lag0", "gate1", "missing")]
    kept, refused = plan.eligible(sleeves, registry, lambda s: gate.get(id(s), 2))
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
    for bad in ({"SPY": {}}, {"SPY": {"primary_exchange": "ARCA", "typo": 1}}):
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
REF = "strats-paper-2026-11-30"
INSTRUMENTS = plan.instruments(
    {"SPY": {"primary_exchange": "ARCA"}, "IEF": {"primary_exchange": "NASDAQ"}}
)
TARGET = plan.Target(pd.Series({"SPY": 0.6, "IEF": 0.4}), True, frozenset({"SPY", "IEF"}), FRIDAY)
FIRST_BATCH = [("IEF", 392, REF), ("SPY", 117, REF)]  # 98% of 40% and 60% of 100,000 cash


class FakeIB:
    """ibkr.IBKR's methods, with TWS keeping every placed order open across runs."""

    def __init__(self, account="DU1234567", close=time(16), rejects=(), crash_after=None):
        self.account_id, self.close, self.rejects = account, close, set(rejects)
        self.crash_after = crash_after
        self.held: dict[str, float] = {}
        self.open: list[tuple[str, int, str]] = []  # (symbol, signed shares, orderRef)

    def account(self):
        return self.account_id

    def cash(self):
        return 100_000.0

    def positions(self):
        return dict(self.held)

    def pending(self, ref):
        out = {}
        for symbol, quantity, order_ref in self.open:
            if order_ref == ref:
                out[symbol] = out.get(symbol, 0) + quantity
        return out

    def session_close(self, instrument, today):
        return None if self.close is None else datetime.combine(today, self.close, NY)

    def what_if(self, instrument, order):
        return "insufficient margin" if order.symbol in self.rejects else None

    def place(self, batch, ref):
        for instrument, order in batch:
            if len(self.open) == self.crash_after:
                raise ConnectionError("killed between submits")
            self.open.append((instrument.symbol, order.quantity, ref))

    def disconnect(self):
        pass


def trade(fake, now=MONDAY_3PM, dry_run=False, target=TARGET, instruments=INSTRUMENTS):
    return ibkr.run(fake, "paper", target, instruments, PRICES, now, dry_run)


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


def test_off_a_fill_day_a_deployed_account_is_left_alone():
    fake = FakeIB()
    fake.held = {"SPY": 50}  # far from target, but no sleeve rebalances today
    assert trade(fake, target=dataclasses.replace(TARGET, fills_today=False)) == []
    assert fake.open == []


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
    fake = FakeIB(close=close)
    now = MONDAY_3PM.replace(hour=hour, minute=minute)
    if refused:
        with pytest.raises(plan.Refused):
            trade(fake, now=now)
        assert fake.open == []
    else:
        trade(fake, now=now)
        assert fake.open == FIRST_BATCH


def test_the_earliest_cutoff_among_the_batch_instruments_applies():
    early_ief = {**INSTRUMENTS, "IEF": plan.Instrument("IEF", "NASDAQ", moc_cutoff=time(15, 30))}
    at_1535 = MONDAY_3PM.replace(minute=35)
    with pytest.raises(plan.Refused):
        trade(FakeIB(), now=at_1535, instruments=early_ief)
    spy_only = dataclasses.replace(TARGET, weights=pd.Series({"SPY": 0.6}))
    fake = FakeIB()
    trade(fake, now=at_1535, instruments=early_ief, target=spy_only)  # IEF is not in this batch
    assert fake.open == [("SPY", 120, REF)]


@pytest.mark.parametrize(
    "fake",
    [
        FakeIB(account="U1234567"),  # a live account
        FakeIB(close=None),  # not a trading day
        FakeIB(rejects={"SPY"}),  # whatIf fails one order, so none is placed
    ],
    ids=["live-account", "holiday", "what-if-fails"],
)
def test_unsafe_runs_refuse_and_place_nothing(fake):
    with pytest.raises(plan.Refused):
        trade(fake)
    assert fake.open == []


def test_a_holding_outside_instruments_refuses():
    fake = FakeIB()
    fake.held = {"TSLA": 5}
    with pytest.raises(plan.Refused):
        trade(fake)
    assert fake.open == []


def test_pending_counts_unfilled_shares_of_live_orders_tagged_today():
    def ib_trade(symbol, action, quantity, filled=0, status="PreSubmitted", ref=REF):
        return types.SimpleNamespace(
            contract=types.SimpleNamespace(symbol=symbol),
            order=types.SimpleNamespace(orderRef=ref, action=action, totalQuantity=quantity),
            orderStatus=types.SimpleNamespace(status=status, filled=filled),
        )

    trades = [
        ib_trade("SPY", "BUY", 120),
        ib_trade("IEF", "SELL", 50, filled=10),
        ib_trade("IEF", "SELL", 7, status="Cancelled"),
        ib_trade("SPY", "BUY", 9, ref="strats-paper-2026-11-27"),
        ib_trade("SPY", "BUY", 5, ref="strats-live-2026-11-30"),
    ]
    assert ibkr.pending_quantities(trades, REF) == {"SPY": 120, "IEF": -40}


def test_orders_reach_ibkr_as_tagged_market_on_close_day_orders():
    assert ibkr.moc_order_fields(Order("SPY", -20), REF, "DU1") == {
        "action": "SELL",
        "totalQuantity": 20,
        "orderType": "MOC",
        "tif": "DAY",
        "orderRef": REF,
        "account": "DU1",
    }


def test_trade_command_sends_gated_sleeves_to_the_broker(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "portfolios").mkdir()
    (tmp_path / "portfolios" / "paper.toml").write_text("[sleeves]\ngood = 0.5\nlag0 = 0.5\n")
    (tmp_path / "instruments.toml").write_text(
        '[SPY]\nprimary_exchange = "ARCA"\nmoc_cutoff = 23:59:59\n'
        '[IEF]\nprimary_exchange = "NASDAQ"\nmoc_cutoff = 23:59:59\n'
    )
    good = strategy()
    good.weights = lambda prices: pd.DataFrame({"SPY": [1.0]}, index=prices.index[-1:])
    monkeypatch.setattr(cli, "discover", lambda: {"good": good, "lag0": strategy(signal_lag=0)})
    monkeypatch.setattr(gates, "highest_valid_gate", lambda strategy: 2)

    def load(symbols, start, end):
        yesterday = pd.Timestamp.now(NY).tz_localize(None).normalize() - pd.Timedelta(days=1)
        days = pd.date_range(end=yesterday, periods=5)
        return pd.DataFrame({s: PRICES[s] for s in symbols}, index=days)

    monkeypatch.setattr(data, "load", load)
    fake = FakeIB()
    fake.session_close = lambda instrument, today: datetime.combine(today, time.max, NY)
    monkeypatch.setattr(ibkr, "IBKR", lambda: fake)
    ref = ibkr.order_ref("paper", datetime.now(NY).date())

    assert cli.main(["trade", "--portfolio", "paper", "--dry-run"]) == 0
    assert fake.open == []
    assert "lag0: not traded" in capsys.readouterr().out
    assert cli.main(["trade", "--portfolio", "paper"]) == 0
    assert fake.open == [("SPY", 100, ref)]  # 0.5 of 100,000 at 500
    fake.account_id = "U1234567"
    assert cli.main(["trade", "--portfolio", "paper"]) == 2


def test_no_eligible_sleeve_never_trades_so_holdings_are_not_sold():
    target = plan.target([])
    assert plan.should_trade(target, {"SPY": 10}) is False
    assert plan.should_trade(target, {}) is False
