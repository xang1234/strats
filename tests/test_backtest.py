import math
import statistics
import warnings

import numpy as np
import pandas as pd
import pytest

from strats.backtest import run

NAN = float("nan")


def prices(dates=None, **series):
    rows = len(next(iter(series.values())))
    index = pd.DatetimeIndex(dates) if dates else pd.bdate_range("2020-01-01", periods=rows)
    return pd.DataFrame(series, index=index)



def test_all_in_one_symbol_equals_its_total_return():
    p = prices(SPY=[100.0, 110.0, 99.0, 108.9])
    w = pd.DataFrame({"SPY": 1.0}, index=p.index)

    result = run(w, p, cost_bps=0, signal_lag=0)

    assert result.equity.tolist() == pytest.approx([1.0, 1.1, 0.99, 1.089])


def test_weights_drift_between_rows_and_reset_on_each_row():
    # One row: A 0.6 -> 0.66 -> 0.726 and B 0.4 -> 0.38 -> 0.38, so equity 1.04 then 1.106.
    # A row every day: 1.04, then back to 60/40 for 0.6 * 10% + 0.4 * 0% = 6%, so 1.04 * 1.06.
    p = prices(A=[100.0, 110.0, 121.0], B=[100.0, 95.0, 95.0])
    once = pd.DataFrame({"A": [0.6], "B": [0.4]}, index=p.index[:1])
    daily = pd.DataFrame({"A": 0.6, "B": 0.4}, index=p.index)

    assert run(once, p, cost_bps=0).equity.tolist() == pytest.approx([1.0, 1.04, 1.106])
    assert run(daily, p, cost_bps=0).equity.tolist() == pytest.approx([1.0, 1.04, 1.04 * 1.06])


def test_a_rebalance_trades_target_minus_drifted_weights_at_cost_per_side():
    # Day 0 buys 50/50 from cash: traded 1.0, equity 0.999. Day 1: A +20% drifts the weights to
    # 6/11 and 5/11, and the row sells 1/22 of A and buys 1/22 of B: traded 1/11.
    p = prices(A=[100.0, 120.0, 120.0], B=[100.0, 100.0, 100.0])
    w = pd.DataFrame({"A": 0.5, "B": 0.5}, index=p.index[:2])

    result = run(w, p, cost_bps=10)

    after = 0.999 * 1.1 * (1 - 1e-3 / 11)
    assert result.equity.tolist() == pytest.approx([0.999, after, after], rel=1e-12)
    assert result.turnover == pytest.approx((1 + 1 / 11) / (2 / 365.25))


@pytest.mark.parametrize("cost_bps", [0, 10, 20])
def test_each_rebalance_pays_turnover_times_cost(cost_bps):
    # All A on day 0 (traded 1.0), all B on day 3 (sell A, buy B: traded 2.0).
    # A: +1%, -2%/1.01, then 103/100 by day 3. B from day 3: 49/50 = 0.98, then 53/50 = 1.06.
    p = prices(A=[100.0, 101.0, 99.0, 103.0, 104.0, 102.0], B=[50.0, 51.0, 52.0, 50.0, 49.0, 53.0])
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[[0, 3]])
    c = cost_bps / 1e4

    entry, switch = 1 - c, 1.03 * (1 - c) * (1 - 2 * c)
    assert run(w, p, cost_bps=cost_bps).equity.tolist() == pytest.approx(
        [entry, entry * 1.01, entry * 0.99, switch, switch * 0.98, switch * 1.06], rel=1e-12
    )


def test_signal_lag_delays_the_fill_by_bars():
    # A returns +10%, -10%, +10%, +20%. A row on day 1 fills at day 1's close with lag 0 and
    # earns -10%, +10%, +20%; with lag 1 it fills at day 2's close and earns +10%, +20%.
    p = prices(A=[100.0, 110.0, 99.0, 108.9, 130.68])
    w = pd.DataFrame({"A": [1.0]}, index=p.index[[1]])

    lag0 = run(w, p, cost_bps=0, signal_lag=0).equity.tolist()
    lag1 = run(w, p, cost_bps=0, signal_lag=1).equity.tolist()

    assert lag0 == pytest.approx([1, 1, 0.9, 0.99, 1.188])
    assert lag1 == pytest.approx([1, 1, 1, 1.1, 1.32])


def test_weekend_rebalance_row_is_filled_on_the_next_trading_close():
    # A calendar month-end row (Sat 29 Feb) cannot earn Monday's +10%, only Tuesday's.
    p = prices(
        ["2020-02-27", "2020-02-28", "2020-03-02", "2020-03-03"], A=[100.0, 100.0, 110.0, 121.0]
    )
    w = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2020-02-29"]))

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 1, 1, 1.1])


def test_rows_before_the_first_close_fill_there_and_the_last_one_wins():
    # Gate 2 scores a window that starts after the strategy's last pre-window row.
    p = prices(["2020-01-06", "2020-01-07"], A=[100.0, 200.0], B=[100.0, 110.0])
    w = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=pd.to_datetime(["2019-12-31", "2020-01-02"])
    )

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 1.1])


def test_weights_columns_align_by_name_and_may_be_a_subset():
    # 0.75 * 104/100 + 0.25 * 80/100 = 0.98; B, absent from the weights, is not held.
    p = prices(A=[100.0, 104.0], B=[100.0, 50.0], C=[100.0, 80.0])
    w = pd.DataFrame({"C": [0.25], "A": [0.75]}, index=p.index[:1])

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 0.98])


def test_nan_weight_is_zero():
    # Half in A at +4%, B's NaN is cash: 1 + 0.5 * 4%.
    p = prices(A=[100.0, 104.0], B=[100.0, 50.0])
    w = pd.DataFrame({"A": [0.5], "B": [NAN]}, index=p.index[:1])

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 1.02])


@pytest.mark.parametrize(
    "weight, expected",
    [
        # short: A worth -1 with cash 2; A goes to -1.1 then -0.99
        (-1.0, [1, 2 - 1.1, 2 - 0.99]),
        # 2x: A worth 2 with cash -1; A goes to 2.2 then 1.98
        (2.0, [1, 2.2 - 1, 1.98 - 1]),
    ],
)
def test_shorts_and_leverage_are_positions_worth_weight_times_equity(weight, expected):
    p = prices(A=[100.0, 110.0, 99.0])
    w = pd.DataFrame({"A": [weight]}, index=p.index[:1])

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx(expected)


def test_a_wipeout_stops_compounding_at_zero():
    # 2x long through a 60% fall is worth 0.8 - 1 = -0.2; the later rally cannot revive it.
    p = prices(A=[100.0, 40.0, 50.0])
    w = pd.DataFrame({"A": [2.0]}, index=p.index[:1])

    result = run(w, p, cost_bps=0)

    assert result.equity.tolist() == [1.0, 0.0, 0.0]
    assert result.cagr == -1.0
    assert result.max_dd == -1.0
    assert math.isfinite(result.sharpe)


def test_cagr_and_years_use_calendar_time():
    # 2000-01-01 to 2004-01-01 is 1461 days, exactly 4 years of 365.25; 16x in 4 years is 100%/yr.
    p = prices(["2000-01-01", "2004-01-01"], A=[100.0, 1600.0])
    w = pd.DataFrame({"A": 1.0}, index=p.index)

    result = run(w, p, cost_bps=0)

    assert result.years == 4
    assert result.cagr == pytest.approx(1.0)


def test_sharpe_is_annualized_mean_over_sample_std_after_costs():
    # All A on day 0 at 10 bps costs 0.1%, counted in the first return against the starting cash.
    # All B on day 2: the switch trades 2.0 and costs 0.2% that day.
    p = prices(A=[100.0, 102.0, 99.96, 99.96, 99.96], B=[50.0, 50.0, 50.0, 51.5, 50.985])
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[[0, 2]])
    returns = [1.02 * (1 - 0.001) - 1, 0.98 * (1 - 0.002) - 1, 0.03, -0.01]

    expected = statistics.mean(returns) / statistics.stdev(returns) * math.sqrt(252)
    assert run(w, p, cost_bps=10).sharpe == pytest.approx(expected)


@pytest.mark.parametrize(
    "p, weight",
    [
        (prices(A=[100.0, 110.0, 99.0]), 0.0),  # all cash: every return is exactly 0
        (prices(A=[100 * 1.01**t for t in range(6)]), 1.0),  # +1% a day, std is rounding noise
        (prices(A=[100.0, 110.0]), 1.0),  # one return has no sample std
    ],
)
def test_sharpe_without_variance_is_zero(p, weight):
    w = pd.DataFrame({"A": [weight]}, index=p.index[:1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run(w, p, cost_bps=0).sharpe == 0.0


def test_max_drawdown_is_worst_fall_from_a_running_peak():
    # Peak 120, trough 90: -25%. The later high of 150 must not pair with the earlier trough.
    p = prices(A=[100.0, 120.0, 90.0, 150.0, 140.0])
    w = pd.DataFrame({"A": [1.0]}, index=p.index[:1])

    assert run(w, p, cost_bps=0).max_dd == pytest.approx(90 / 120 - 1)


def test_max_drawdown_counts_from_the_starting_cash():
    # Entry at 10 bps leaves 0.999, then A falls 20%: the loss from 1.0 is 1 - 0.999 * 0.8.
    p = prices(A=[100.0, 80.0])
    w = pd.DataFrame({"A": [1.0]}, index=p.index[:1])

    assert run(w, p, cost_bps=10).max_dd == pytest.approx(0.999 * 0.8 - 1)


def test_turnover_is_traded_fraction_per_year():
    # buy A (1.0) then switch to B (2.0) over 4 calendar years: 3.0 / 4
    p = prices(
        ["2000-01-01", "2002-01-01", "2004-01-01"], A=[100.0, 110.0, 99.0], B=[100.0, 90.0, 100.0]
    )
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[:2])

    assert run(w, p, cost_bps=0).turnover == pytest.approx(0.75)


@pytest.mark.parametrize(
    "b, bad_day",
    [
        ([NAN, NAN, 100.0, 101.0], "2020-01-01"),  # bought before listing
        ([100.0, NAN, 101.0, 102.0], "2020-01-02"),  # held through a gap
        ([100.0, 101.0, NAN, NAN], "2020-01-03"),  # held past delisting
    ],
)
def test_a_nonzero_position_on_a_bar_without_a_price_is_rejected(b, bad_day):
    p = prices(A=[100.0] * 4, B=b)
    w = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=p.index[:1])

    with pytest.raises(ValueError, match=rf"B.*{bad_day}"):
        run(w, p, cost_bps=0)


def test_zero_weight_before_listing_and_a_fill_on_the_listing_bar_are_allowed():
    # B lists on day 2. Day 0 holds A with B at 0; day 2 switches into B at its first close.
    p = prices(A=[100.0, 100.0, 100.0, 100.0], B=[NAN, NAN, 100.0, 110.0])
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[[0, 2]])

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 1, 1, 1.1])


def unordered(frame):
    return frame.iloc[::-1]


def duplicated(frame):
    return pd.concat([frame, frame.iloc[:1]]).sort_index()


@pytest.mark.parametrize(
    "change",
    [
        lambda w, p: (w.assign(ZZZ=0.5), p, 0),
        lambda w, p: (unordered(w), p, 0),
        lambda w, p: (duplicated(w), p, 0),
        lambda w, p: (w, unordered(p), 0),
        lambda w, p: (w, duplicated(p), 0),
        lambda w, p: (w, p, -1),
    ],
    ids=["unknown-symbol", "weights-order", "weights-dupes", "prices-order", "prices-dupes", "lag"],
)
def test_malformed_inputs_are_rejected(change):
    p = prices(A=[100.0, 101.0, 102.0])
    w = pd.DataFrame({"A": [0.5, 1.0]}, index=p.index[:2])
    weights, closes, lag = change(w, p)

    with pytest.raises(ValueError):
        run(weights, closes, cost_bps=0, signal_lag=lag)


def test_equity_matches_an_independent_drift_loop_on_random_data():
    # Monthly-ish rows over 3 symbols with a short, checked against a plain shares-and-cash loop.
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2020-01-01", periods=120)
    p = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.01, (120, 3)), axis=0),
        index=index,
        columns=list("ABC"),
    )
    w = pd.DataFrame(rng.uniform(-0.5, 1.0, (6, 3)), index=index[::20], columns=list("ABC"))
    c = 5 / 1e4

    shares, cash, expected = np.zeros(3), 1.0, []
    for day, close in zip(index, p.to_numpy()):
        value = cash + shares @ close
        if day in w.index:
            target = w.loc[day].to_numpy()
            value -= np.abs(target * value - shares * close).sum() * c
            shares = target * value / close
            cash = value - shares @ close
        expected.append(value)

    assert run(w, p, cost_bps=5).equity.tolist() == pytest.approx(expected, rel=1e-12)


def test_a_hedge_that_nets_to_zero_reads_sharpe_zero_not_float_noise():
    days = pd.bdate_range("2020-01-01", periods=252)
    rng = np.random.default_rng(0)
    a = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
    prices = pd.DataFrame({"A": a, "B": np.pi * a}, index=days)
    weights = pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=days[:1])
    assert run(weights, prices, cost_bps=0.0).sharpe == 0.0


@pytest.mark.parametrize("rows", [0, 1])
def test_fewer_than_two_price_rows_is_rejected(rows):
    days = pd.bdate_range("2020-01-01", periods=rows)
    prices = pd.DataFrame({"A": [100.0] * rows}, index=days)
    with pytest.raises(ValueError, match="at least 2 rows"):
        run(pd.DataFrame({"A": [1.0]}, index=days[:1]), prices, 0.0)


def test_a_first_bar_trade_cost_lowers_sharpe():
    """Flat prices: the only return is the entry cost, so Sharpe is negative, not zero."""
    days = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0] * 5, "B": [100.0, 100.0, 100.0, 100.0, 101.0]}, index=days)
    weights = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=days[:1])
    result = run(weights, prices, cost_bps=10.0)
    assert result.cagr < 0
    assert result.sharpe < 0
