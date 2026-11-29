import numpy as np
import pandas as pd

from strats import backtest
from strats.strategies.own_svix_capped import BAND, CAP, weights

DAYS = pd.bdate_range("2020-01-01", periods=60)


def prices(svix_daily: float, contango) -> pd.DataFrame:
    vix = pd.Series(np.where(contango, 15.0, 25.0), index=DAYS)
    return pd.DataFrame(
        {"SVIX": 10 * (1 + svix_daily) ** np.arange(len(DAYS)), "^VIX": vix, "^VIX3M": 20.0},
        index=DAYS,
    )


def test_flat_svix_in_contango_trades_once_and_cash_otherwise_never():
    assert weights(prices(0.0, True)).to_dict() == {"SVIX": {DAYS[0]: CAP}}
    assert weights(prices(0.0, False)).empty


def test_signal_flips_trade_to_cap_and_back_to_cash():
    contango = (np.arange(len(DAYS)) // 20) % 2 == 0  # 20 days on, 20 off, 20 on
    rows = weights(prices(0.0, contango))["SVIX"]
    assert rows.to_dict() == {DAYS[0]: CAP, DAYS[20]: 0.0, DAYS[40]: CAP}


def test_drift_past_the_band_resets_to_cap():
    rows = weights(prices(0.01, True))["SVIX"]
    assert (rows == CAP).all() and len(rows) > 1
    days_between = DAYS.get_loc(rows.index[1]) - DAYS.get_loc(rows.index[0])
    drifted = CAP * 1.01**days_between / (1 - CAP + CAP * 1.01**days_between)
    held_before = CAP * 1.01 ** (days_between - 1) / (1 - CAP + CAP * 1.01 ** (days_between - 1))
    assert held_before - CAP <= BAND < drifted - CAP


def test_no_rows_backtests_as_cash_instead_of_crashing():
    p = prices(0.0, False)
    result = backtest.run(weights(p), p, cost_bps=5.0, signal_lag=1)
    assert result.cagr == 0.0 and result.turnover == 0.0


def test_a_crash_on_the_flip_day_still_emits_the_exit_row():
    """Drifted near the lower band, SVIX loses 96% the day the signal flips to cash."""
    svix = pd.Series(10.0, index=DAYS)
    svix.iloc[1:] = 10.0 * 0.95  # drift down: held ~0.289, inside the band
    svix.iloc[10:] = 10.0 * 0.95 * 0.04
    contango = np.arange(len(DAYS)) < 10
    p = pd.DataFrame(
        {"SVIX": svix, "^VIX": np.where(contango, 15.0, 25.0), "^VIX3M": 20.0}, index=DAYS
    )
    assert weights(p)["SVIX"].get(DAYS[10]) == 0.0
