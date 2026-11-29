import sys
import tomllib
import types
from datetime import date, time
from pathlib import Path

import pandas as pd
import pytest

from strats.execution import plan
from strats.execution.plan import Order
from strats.spec import Spec

PRICES = {"SPY": 500.0, "IEF": 100.0}
CLOSES = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-27"])  # Thanksgiving skipped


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
    assert target.fills_today
    assert target.weights.to_dict() == pytest.approx({"SPY": 0.5, "IEF": 0.5})
    held = {"SPY": 100, "IEF": 500}  # 50,000 each of a 100,000 NAV
    assert plan.orders(target.weights, 100_000, held, {}, PRICES) == []


def test_pending_orders_equal_to_the_deltas_emit_nothing():
    weights = {"SPY": 0.6, "IEF": 0.4}
    assert plan.orders(weights, 100_000, {}, {}, PRICES) == [Order("IEF", 400), Order("SPY", 120)]
    assert plan.orders(weights, 100_000, {}, {"SPY": 120, "IEF": 400}, PRICES) == []


def test_sells_fund_buys_and_quantities_round_toward_zero():
    # No cash: selling all 20 SPY (10,000) pays for 100 IEF at 100.
    assert plan.orders({"IEF": 1.0}, 10_000, {"SPY": 20}, {}, PRICES) == [
        Order("IEF", 100),
        Order("SPY", -20),
    ]
    # Half of 10,200 is 10.2 SPY, so 20.4 held sells 10.2, rounded toward zero to 10.
    assert plan.orders({"SPY": 0.5}, 10_200, {"SPY": 20.4}, {}, PRICES) == [Order("SPY", -10)]


def test_buys_never_spend_more_than_the_cash_left():
    # NAV 10,000 = 9,950 cash + 1 SPY at 50. Selling it is under the $100 minimum, so only 9,950
    # can buy IEF: 99 shares, not the 100 that 100% of NAV asks for.
    prices = {"SPY": 50.0, "IEF": 100.0}
    assert plan.orders({"IEF": 1.0}, 10_000, {"SPY": 1}, {}, prices) == [Order("IEF", 99)]
    # 6,000 of pending IEF buys leaves 4,000 of 10,000 cash; SPY wants 5,000 and gets 8 shares.
    weights = {"SPY": 0.5, "IEF": 0.6}
    assert plan.orders(weights, 10_000, {}, {"IEF": 60}, PRICES) == [Order("SPY", 8)]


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
    deployed = {"SPY": 10}
    assert plan.should_trade(target, deployed, {}) is fills
    assert plan.should_trade(target, {}, {}) is True  # first deployment trades any day
    assert plan.should_trade(target, {}, deployed) is fills  # pending orders count as deployed
    assert target.weights["SPY"] == (1.0 if row_date == "2026-11-30" else 0.5)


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

