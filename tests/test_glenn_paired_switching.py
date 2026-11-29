import numpy as np
import pandas as pd

from strats.strategies import discover
from strats.strategies.glenn_paired_switching import LOOKBACK_DAYS, weights


def test_registry_discovers_it():
    assert "glenn-paired-switching" in discover()


def test_holds_the_etf_with_the_higher_three_month_gain_at_month_ends():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    t = np.arange(len(days))
    # SPY climbs steadily; TLT falls for the first half of the year, then rallies faster.
    spy = 100 * 1.001**t
    tlt = np.where(t < 130, 100 * 0.999**t, 100 * 0.999**130 * 1.004 ** (t - 130))
    w = weights(pd.DataFrame({"SPY": spy, "TLT": tlt}, index=days))

    assert w.index[0] > days[LOOKBACK_DAYS - 1]  # no row until both ratios exist
    assert w.index.to_period("M").is_unique and w.index.isin(days).all()
    assert (w.sum(axis=1) == 1).all()
    assert w.loc["2020-06-30"].to_dict() == {"SPY": 1.0, "TLT": 0.0}
    assert w.loc["2020-12-31"].to_dict() == {"SPY": 0.0, "TLT": 1.0}


def test_a_tie_stays_in_spy():
    days = pd.bdate_range("2020-01-01", "2020-06-30")
    w = weights(pd.DataFrame({"SPY": 100.0, "TLT": 50.0}, index=days))
    assert (w["SPY"] == 1).all()
