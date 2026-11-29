import math

import numpy as np
import pandas as pd
import pytest

from strats.overlays import vol_target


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


@pytest.mark.parametrize("raw", [1, True])
def test_vol_target_scales_int_and_bool_weights_like_floats(raw):
    p = alternating(0.01)
    as_float = pd.DataFrame({"A": 1.0}, index=p.index[20:])
    other = pd.DataFrame({"A": raw}, index=p.index[20:])
    pd.testing.assert_frame_equal(
        vol_target(other, p, 0.10, 10, 2.0), vol_target(as_float, p, 0.10, 10, 2.0)
    )
