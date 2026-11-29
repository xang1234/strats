import numpy as np
import pandas as pd
import pytest

from strats.strategies import industry_trend, vol_target_spy


def closes(returns_by_symbol, symbols):
    """Closes from 100 for each symbol; symbols without a return path stay flat."""
    days = len(next(iter(returns_by_symbol.values())))
    index = pd.bdate_range("2020-01-01", periods=days + 1)
    flat = np.zeros(days)
    return pd.DataFrame(
        {
            s: 100 * np.cumprod([1.0, *(1 + np.asarray(returns_by_symbol.get(s, flat)))])
            for s in symbols
        },
        index=index,
    )


def alternate(a, b, days):
    return [a if t % 2 == 0 else b for t in range(days)]


def test_industry_trend_enters_on_a_breakout_sized_by_volatility_and_exits_on_the_stop():
    path = alternate(-0.005, 0.003, 80) + alternate(0.02, 0.0, 60) + [-0.05] * 10
    p = closes({"XLF": path}, industry_trend.UNIVERSE)
    p[list(industry_trend.UNIVERSE[11:])] = np.nan  # 20 ETFs not listed yet: N = 11

    w = industry_trend.weights(p)["XLF"]

    # Last 14 returns alternate 2% and 0%: sample std 2% * sqrt(1/4 * 14/13).
    sized = 0.015 / 11 / (0.02 * np.sqrt(0.25 * 14 / 13))
    assert w.iloc[80] == 0  # the drift down never reaches the upper band
    assert w.iloc[140] == pytest.approx(sized)
    assert w.iloc[-1] == 0  # the fall broke the trailing stop


def test_industry_trend_caps_gross_exposure_at_200_percent():
    # Calm uptrends everywhere: each ETF alone would get 0.93x, 29x in total.
    p = closes(
        {s: alternate(0.006, 0.004, 100) for s in industry_trend.UNIVERSE}, industry_trend.UNIVERSE
    )

    last = industry_trend.weights(p).iloc[-1]

    assert last.to_numpy() == pytest.approx(2 / 31)


@pytest.mark.parametrize("strategy", [industry_trend, vol_target_spy])
def test_weights_read_no_close_after_a_rows_date(strategy):
    rng = np.random.default_rng(0)
    symbols = strategy.SPEC.universe
    p = closes({s: rng.normal(0.0005, 0.015, 400) for s in symbols}, symbols)
    cut = p.index[300]
    shocked = p.copy()
    shocked.loc[shocked.index > cut] *= 1 + rng.random((100, len(symbols)))

    before, after = strategy.weights(p), strategy.weights(shocked)

    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])
    assert not before.loc[cut:].iloc[1:].equals(after.loc[cut:].iloc[1:])
