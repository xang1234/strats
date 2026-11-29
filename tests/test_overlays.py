import math

import numpy as np
import pandas as pd
import pytest

from strats.backtest import run
from strats.overlays import tranche, vol_target


def alternating(r, days=60):
    """Closes whose daily simple returns alternate +r, -r: every window of them has the same std."""
    steps = [1 + r * (-1) ** t for t in range(days - 1)]
    index = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame({"A": 100 * np.cumprod([1.0, *steps])}, index=index)


def random_walk(seed, symbols=1, days=252 * 10):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2000-01-03", periods=days)
    steps = 1 + rng.normal(0.0003, 0.01, (days, symbols))
    return pd.DataFrame(
        100 * np.cumprod(steps, axis=0), index=index, columns=[f"S{i}" for i in range(symbols)]
    )


def equal_weight_monthly(prices):
    """The ADDING_A_PAPER template: equal weight, rebalanced at each month's last close."""
    month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index
    return pd.DataFrame(1 / len(prices.columns), index=month_ends, columns=prices.columns)


@pytest.mark.parametrize(
    "r, base, expected",
    [
        # 10 returns of +-1%: std 1% * sqrt(10/9), so 10% / 16.73% = 0.598x, under the cap
        (0.01, 1.0, 0.10 / (0.01 * math.sqrt(10 / 9) * math.sqrt(252))),
        (0.01, 0.5, 0.10 / (0.01 * math.sqrt(10 / 9) * math.sqrt(252))),  # same size from half
        (0.002, 1.0, 2.0),  # 10% / 3.35% = 2.99x, capped at max_lev
        (0.002, 0.5, 2.0),  # the cap is on gross exposure, not on the scale factor
    ],
)
def test_vol_target_on_constant_vol_gives_constant_leverage_capped(r, base, expected):
    p = alternating(r)
    w = pd.DataFrame({"A": base}, index=p.index)

    out = vol_target(w, p, target=0.10, lookback=10, max_lev=2.0)

    assert (out["A"].iloc[:10] == 0).all()  # fewer than 10 returns of history: cash
    assert out["A"].iloc[10:].to_numpy() == pytest.approx(expected, rel=1e-9)


def test_vol_target_reads_no_close_after_a_rows_date():
    p = random_walk(0, symbols=2, days=300)
    w = pd.DataFrame({"S0": 0.7, "S1": 0.3}, index=p.index)
    cut = p.index[200]
    later = p.copy()
    later.loc[later.index > cut] *= 1.5 + np.random.default_rng(1).random((99, 2))

    before = vol_target(w, p, 0.10, 20, 3.0)
    after = vol_target(w, later, 0.10, 20, 3.0)

    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])
    assert not before.loc[cut:].iloc[1:].equals(after.loc[cut:].iloc[1:])


@pytest.mark.parametrize("day", ["2000-03-04", "2000-03-05"])  # Saturday, Sunday
def test_vol_target_sizes_a_weekend_row_from_fridays_close(day):
    p = random_walk(0, days=300)
    on = [pd.Timestamp(day), pd.Timestamp("2000-03-03"), pd.Timestamp("2000-03-06")]

    weekend, friday, monday = (
        vol_target(pd.DataFrame({"S0": [1.0]}, index=[d]), p, 0.10, 10, 3.0).iloc[0, 0] for d in on
    )

    assert weekend == friday != monday


def test_tranche_of_one_is_the_strategy():
    p = random_walk(2, symbols=3, days=400)

    pd.testing.assert_frame_equal(tranche(equal_weight_monthly, 1)(p), equal_weight_monthly(p))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_tranche_equity_is_the_mean_of_copies_rebalanced_on_staggered_days(n):
    # Copy k rebalances k * 21 // n trading days after each month's last close. Run alone with
    # all of equity, its curve is n times that copy's slice, so the tranched curve is their mean.
    p = random_walk(3, symbols=3, days=500)
    month_ends = p.index.get_indexer(equal_weight_monthly(p).index)
    copies = []
    for k in range(n):
        bars = month_ends + k * 21 // n
        rows = pd.DataFrame(1 / 3, index=p.index[bars[bars < len(p)]], columns=p.columns)
        copies.append(run(rows, p, cost_bps=0).equity)

    tranched = run(tranche(equal_weight_monthly, n)(p), p, cost_bps=0).equity

    assert tranched.to_numpy() == pytest.approx(sum(copies).to_numpy() / n, rel=1e-12)


def test_tranching_spreads_turnover_but_does_not_lower_it():
    # Each copy is the strategy on a shifted calendar, so on a random walk it turns over as much
    # as the strategy does, and the tranched turnover is the copies' mean. PLAN.md expected it to
    # be lower. Over 40 twenty-year walks the ratio averaged 0.997 with a 0.012 spread per walk.
    ratios = []
    for seed in range(8):
        p = random_walk(seed, symbols=5)
        base = run(equal_weight_monthly(p), p, cost_bps=0).turnover
        ratios.append(run(tranche(equal_weight_monthly, 3)(p), p, cost_bps=0).turnover / base)

    assert np.mean(ratios) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("n", [0, 22])
def test_tranche_needs_one_to_twenty_one_copies(n):
    with pytest.raises(ValueError):
        tranche(equal_weight_monthly, n)


@pytest.mark.parametrize("raw", [1, True])
def test_vol_target_scales_int_and_bool_weights_like_floats(raw):
    p = alternating(0.01)
    as_float = pd.DataFrame({"A": 1.0}, index=p.index[20:])
    other = pd.DataFrame({"A": raw}, index=p.index[20:])
    pd.testing.assert_frame_equal(
        vol_target(other, p, 0.10, 10, 2.0), vol_target(as_float, p, 0.10, 10, 2.0)
    )


def test_tranche_with_less_history_than_a_copys_offset_skips_that_copy():
    p = random_walk(5, days=7)
    weights = tranche(equal_weight_monthly, 2)(p)  # copy 1 starts 10 days in
    assert (weights.index <= p.index[-1]).all()


def test_a_wiped_out_levered_copy_stays_in_cash():
    days = pd.bdate_range("2020-01-01", "2020-04-30")
    a = pd.Series(100.0, index=days)
    a[days >= "2020-02-10"] = 40.0  # -60%: a 2x copy holding through it is wiped out
    p = pd.DataFrame({"A": a})

    def levered(prices):
        month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index
        return pd.DataFrame(2.0, index=month_ends, columns=["A"])

    weights = tranche(levered, 2)(p)
    assert (weights["A"] <= 2.0 + 1e-12).all() and (weights["A"] >= 0).all()


def test_a_copy_wiped_out_between_its_rows_stays_out_after_prices_recover():
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    a = pd.Series(100.0, index=days)
    a[(days >= "2020-02-10") & (days < "2020-02-14")] = 40.0  # -60% then back to 100
    p = pd.DataFrame({"A": a})

    def two_then_one(prices):
        month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index
        return pd.DataFrame(
            [[2.0 if d < pd.Timestamp("2020-02-01") else 1.0] for d in month_ends],
            index=month_ends,
            columns=["A"],
        )

    weights = tranche(two_then_one, 2)(p)["A"]
    # Copy 0 held 2x through the dip and is wiped out. On 2020-02-28 it would rebalance to 1x if
    # it were still alive (combined 1.5); wiped out, only copy 1's 2x from 2020-02-14 remains.
    assert weights.loc["2020-02-28"] == pytest.approx(2.0)
