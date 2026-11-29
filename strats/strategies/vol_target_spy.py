"""SPY held at 10% volatility: the 'HistVol' index of Distaso, Mele and Zarattini (2026).

The white paper compares volatility forecasts for a 10% target index on SPY, rebalanced daily
from 2008 to 2025 (Table 2). Its own NextVoL forecast needs intraday data and is proprietary.
HistVol, the rolling standard deviation of daily returns, needs only closes, so it is the row
reproduced here, with the paper's rule: exposure = target / forecast, applied to the next day.
"""

from datetime import date

import pandas as pd

from strats.overlays import vol_target
from strats.spec import Spec

TARGET = 0.10  # the paper's sigma*
# The paper does not state the window. It is the N whose uncapped, cost-free index best matches
# Table 2's rolling 252-day volatility statistics for HistVol (AvgVol 11.50, VVol 0.68, V1 10.05,
# V5 10.33, V50 11.43, V95 12.71, V99 12.96), which are not among the claims below.
# N = 20 misses them by 0.17 points rms; 21 by 0.22, 14 by 0.37, 63 by 0.93, 252 by 2.89.
LOOKBACK = 20
MAX_LEV = 2.0  # the paper sets no cap; 2x is Reg T's limit for positions held overnight

SPEC = Spec(
    id="distaso-vol-target-spy",
    source="concretum",
    url="https://concretumgroup.com/wp-content/uploads/2026/04/NextVol_WhitePaper.pdf",
    published=date(2026, 4, 15),  # the white paper's date; Concretum lists it on 2026-04-21
    in_sample=(date(2008, 1, 1), date(2025, 12, 31)),
    universe=("SPY",),
    rebalance="D",
    signal_lag=1,
    # Table 2, HistVol: CAGR 8.77%, Sharpe 0.73, MDD -21.05%, before costs and with cash at 0%.
    claims={"cagr": 0.0877, "sharpe": 0.73, "max_dd": -0.2105},
    # The paper's Sharpe uses log returns (ln(1.0877) / 11.62% = 0.72). backtest.run uses simple
    # returns, which adds about vol / 2 = 0.06 here, inside the 0.10.
    tolerance={"cagr": 0.01, "sharpe": 0.10, "max_dd": 0.03},
    # Still earns for its risk and holds drawdowns near the paper's 21%, over 3 years or more, so
    # the test spans more than one volatility regime.
    oos_pass={"sharpe_min": 0.3, "max_dd_min": -0.25, "years_min": 3},
    cost_bps=1.0,  # SPY's half-spread plus IBKR's commission is under 0.2 bp; the rest is slippage
)


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    """All in SPY, sized every day to TARGET over the last LOOKBACK daily returns."""
    spy = prices[["SPY"]]
    return vol_target(pd.DataFrame({"SPY": 1.0}, index=spy.index), spy, TARGET, LOOKBACK, MAX_LEV)
