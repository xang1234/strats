"""Long-only trend following on 31 SPDR sector ETFs: Zarattini and Antonacci (2024), Section 6.

The rules come from Section 3 and read closes only. An ETF goes long when its close reaches the
previous day's upper band, the lower of a 20-day Donchian high and a 20-day Keltner upper line.
It exits when a close falls below its trailing stop. The stop starts at the lower band, the higher
of a 40-day Donchian low and a 40-day Keltner lower line, and never moves down. Each long is sized
so that its 14-day volatility contributes 1.5% / N of daily portfolio volatility, with N the ETFs
priced that day (31 from June 2018), and the book is scaled down to 200% gross whenever it would
exceed that. Every day is a rebalance.
"""

from datetime import date

import numpy as np
import pandas as pd

from strats.spec import Spec

UNIVERSE = (  # Table 6
    *("XLF", "XLK", "XLE", "XLV", "XLI", "XBI", "XLU", "XLP", "XLY", "KRE", "XLB"),
    *("XLC", "XRT", "XOP", "XLRE", "XHB", "KBE", "XME", "KIE", "XSD", "XAR", "XES"),
    *("KCE", "XNTK", "XHE", "XSW", "XPH", "XTN", "XHS", "XITK", "XTL"),
)
DAILY_VOL = 0.015  # portfolio target, split equally across the ETFs
VOL_DAYS = 14
MAX_GROSS = 2.0
ATR_PER_MOVE = (
    1.4  # the paper's close-only Keltner width: ATR is about 1.4x the mean |close change|
)

SPEC = Spec(
    id="zarattini-industry-trend",
    source="concretum",
    url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4857230",
    published=date(2024, 6, 7),  # Concretum's listing; the PDF says "First Version: June 17, 2024"
    in_sample=(date(1926, 7, 1), date(2024, 3, 31)),  # rules set on French's 48 industries
    # The ETF results span 2005-2024, but 3 of the 31 ETFs list after 2015 (XLC on 2018-06-19),
    # and gate 1 needs every symbol priced from the window's start.
    claims_window=(date(2018, 7, 1), date(2024, 3, 31)),
    universe=UNIVERSE,
    rebalance="D",
    signal_lag=1,
    # Table 8's monthly returns for the Timing ETFs portfolio, July 2018 to March 2024: CAGR
    # 7.13%, and Sharpe 0.60 and max DD -15.1% measured on months. Over 2005-2024 the same table
    # compounds to Table 7's 7.7% CAGR, and Table 7's daily Sharpe (0.61) and max DD (-24%) sit
    # 0.06 below and 1.6 points deeper than Table 8's monthly ones (0.67, -22.4%).
    claims={"cagr": 0.0713, "sharpe": 0.60, "max_dd": -0.151},
    # CAGR: cash and borrowing cost 0% here but T-bills in the paper, costs are 2 bp per side
    # against its ~0.5 bp, and its rebalance threshold is unstated (Table 9 spans 7.0-8.1%).
    # Sharpe and max DD also allow for daily against monthly measurement, as above.
    tolerance={"cagr": 0.015, "sharpe": 0.15, "max_dd": 0.05},
    # Two years hold about 400 trades at the paper's 6.6 per sector a year. The drawdown bound is
    # the paper's worst over 2005-2024, with a point of room.
    oos_pass={"sharpe_min": 0.3, "max_dd_min": -0.25, "years_min": 2},
    # The paper's $0.0035 a share is about 0.5 bp at these prices. The rest covers spreads on the
    # thin ETFs: XTL, XITK and XHS trade under $1M a day.
    cost_bps=2.0,
)


def _keltner(closes: pd.DataFrame, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The channel's mid line and its half width at k = 2."""
    width = ATR_PER_MOVE * 2 * closes.diff().abs().rolling(days).mean()
    return closes.ewm(span=days, adjust=False).mean(), width


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    closes = prices[list(UNIVERSE)]
    mid_20, width_20 = _keltner(closes, 20)
    mid_40, width_40 = _keltner(closes, 40)
    upper = np.minimum(closes.rolling(20).max(), mid_20 + width_20).shift().to_numpy()
    lower = np.maximum(closes.rolling(40).min(), mid_40 - width_40).to_numpy()

    close = closes.to_numpy()
    held, stop = np.zeros(close.shape[1], bool), np.full(close.shape[1], -np.inf)
    long = np.zeros(close.shape, bool)
    for t in range(len(close)):
        # A long stays while the close holds yesterday's stop; a flat ETF enters at the band.
        held = np.where(held, close[t] >= stop, close[t] >= upper[t])
        stop = np.where(held, np.fmax(stop, lower[t]), -np.inf)  # a new long starts at the band
        long[t] = held

    vol = closes.pct_change(fill_method=None).rolling(VOL_DAYS).std()
    # Before 2018 N counts only the ETFs listed by then, which tracks Table 8 over 2005-2017.
    per_etf = DAILY_VOL / closes.notna().sum(axis=1)
    sized = (pd.DataFrame(long, closes.index, closes.columns) / vol).mul(per_etf, axis=0)
    sized = sized.where(vol > 0, 0.0)
    return sized.mul(np.minimum(1.0, MAX_GROSS / sized.sum(axis=1)), axis=0)
