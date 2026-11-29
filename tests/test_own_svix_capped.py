import numpy as np
import pandas as pd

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
