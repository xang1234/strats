import math

import pandas as pd
import pytest

from strats.backtest import run


def prices(dates=None, **series):
    rows = len(next(iter(series.values())))
    index = pd.DatetimeIndex(dates) if dates else pd.bdate_range("2020-01-01", periods=rows)
    return pd.DataFrame(series, index=index)


def daily_returns(result):
    return (result.equity / result.equity.shift() - 1).iloc[1:]


def test_all_in_one_symbol_equals_its_total_return():
    p = prices(SPY=[100.0, 110.0, 99.0, 108.9])
    w = pd.DataFrame({"SPY": 1.0}, index=p.index)

    result = run(w, p, cost_bps=0, signal_lag=0)

    assert result.equity.tolist() == pytest.approx([1.0, 1.1, 0.99, 1.089])


def test_constant_60_40_matches_hand_computed_series():
    # day 1: 0.6 * 10% + 0.4 * -5% = 4%; day 2: 0.6 * 10% + 0.4 * 0% = 6%
    p = prices(A=[100.0, 110.0, 121.0], B=[100.0, 95.0, 95.0])
    w = pd.DataFrame({"A": 0.6, "B": 0.4}, index=p.index)

    result = run(w, p, cost_bps=0, signal_lag=0)

    assert result.equity.tolist() == pytest.approx([1.0, 1.04, 1.04 * 1.06])


def test_doubling_cost_lowers_each_day_by_turnover_times_cost():
    # Sparse rebalance rows: all A on day 0, all B on day 3. Held from the next bar, the switch
    # trades 1.0 on day 1 (buy A) and 2.0 on day 4 (sell A, buy B).
    p = prices(A=[100.0, 101.0, 99.0, 103.0, 104.0, 102.0], B=[50.0, 51.0, 52.0, 50.0, 49.0, 53.0])
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[[0, 3]])

    once = daily_returns(run(w, p, cost_bps=10, signal_lag=0))
    twice = daily_returns(run(w, p, cost_bps=20, signal_lag=0))

    assert (twice - once).tolist() == pytest.approx(
        [-1 * 10 / 1e4, 0, 0, -2 * 10 / 1e4, 0], abs=1e-12
    )


def test_one_more_bar_of_signal_lag_shifts_the_curve_by_one_bar():
    p = prices(A=[100 * 1.01**t for t in range(5)])
    w = pd.DataFrame({"A": [1.0]}, index=p.index[[1]])

    lag0 = run(w, p, cost_bps=0, signal_lag=0).equity.tolist()
    lag1 = run(w, p, cost_bps=0, signal_lag=1).equity.tolist()

    assert lag0 == pytest.approx([1, 1, 1.01, 1.01**2, 1.01**3])
    assert lag1 == pytest.approx([1, 1, 1, 1.01, 1.01**2])


def test_weekend_rebalance_row_is_filled_on_the_next_trading_close():
    # A calendar month-end row (Sat 29 Feb) cannot earn Monday's +10%, only Tuesday's.
    p = prices(
        ["2020-02-27", "2020-02-28", "2020-03-02", "2020-03-03"], A=[100.0, 100.0, 110.0, 121.0]
    )
    w = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2020-02-29"]))

    assert run(w, p, cost_bps=0).equity.tolist() == pytest.approx([1, 1, 1, 1.1])


def test_cagr_and_years_use_calendar_time():
    # 2000-01-01 to 2004-01-01 is 1461 days, exactly 4 years of 365.25; 16x in 4 years is 100%/yr.
    p = prices(["2000-01-01", "2004-01-01"], A=[100.0, 1600.0])
    w = pd.DataFrame({"A": 1.0}, index=p.index)

    result = run(w, p, cost_bps=0)

    assert result.years == 4
    assert result.cagr == pytest.approx(1.0)


def test_sharpe_is_annualized_mean_over_sample_std():
    # returns 2%, 0, 2%, 0: mean 1%, sample std 2% / sqrt(3), Sharpe = sqrt(3) / 2 * sqrt(252)
    p = prices(A=[100.0, 102.0, 102.0, 104.04, 104.04])
    w = pd.DataFrame({"A": 1.0}, index=p.index)

    assert run(w, p, cost_bps=0).sharpe == pytest.approx(math.sqrt(3 * 252) / 2)


def test_max_drawdown_is_worst_fall_from_peak():
    p = prices(A=[100.0, 120.0, 90.0, 100.0])
    w = pd.DataFrame({"A": 1.0}, index=p.index)

    assert run(w, p, cost_bps=0).max_dd == pytest.approx(90 / 120 - 1)


def test_turnover_is_traded_fraction_per_year():
    # buy A (1.0) then switch to B (2.0) over 4 calendar years: 3.0 / 4
    p = prices(
        ["2000-01-01", "2002-01-01", "2004-01-01"], A=[100.0, 110.0, 99.0], B=[100.0, 90.0, 100.0]
    )
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=p.index[:2])

    assert run(w, p, cost_bps=0).turnover == pytest.approx(0.75)


def test_weights_for_a_symbol_without_prices_are_rejected():
    p = prices(A=[100.0, 101.0])
    w = pd.DataFrame({"A": 0.5, "ZZZ": 0.5}, index=p.index)

    with pytest.raises(ValueError):
        run(w, p, cost_bps=0)
