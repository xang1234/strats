import numpy as np
import pandas as pd
import pytest

from strats.strategies.faber_gtaa import weights


def test_holds_20pct_above_the_sma_and_cash_below():
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    up = np.linspace(100, 200, len(days))
    w = weights(pd.DataFrame({"UP": up, "DOWN": up[::-1]}, index=days))
    assert (w.iloc[:9] == 0).all().all()  # fewer than ten month-ends: no SMA, so cash
    assert (w["UP"].iloc[9:] == 0.2).all()
    assert (w["DOWN"].iloc[9:] == 0).all()


@pytest.mark.parametrize("end", ["2021-05-31", "2021-06-15"])
def test_rows_fall_on_month_ends_only(end):
    days = pd.bdate_range("2020-01-01", end)
    w = weights(pd.DataFrame({"A": np.linspace(100, 200, len(days))}, index=days))
    assert all(d == days[days.to_period("M") == d.to_period("M")].max() for d in w.index)
    assert w.index[-1] == pd.Timestamp("2021-05-31")  # June 2021 is still trading at 06-15
    assert len(w) == 17


def test_no_row_uses_a_close_after_its_date():
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    walk = np.random.default_rng(0).normal(0, 0.02, (len(days), 3)).cumsum(axis=0)
    prices = pd.DataFrame(100 * np.exp(walk), index=days, columns=["A", "B", "C"])
    full = weights(prices)
    assert set(np.unique(full.iloc[9:])) == {0.0, 0.2}  # the walk crosses its SMA
    for d in full.index:
        pd.testing.assert_series_equal(weights(prices.loc[:d]).iloc[-1], full.loc[d])
