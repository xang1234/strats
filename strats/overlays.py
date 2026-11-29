"""Overlays: functions from target weights to target weights. No I/O.

Tranching is not here. A weights transform cannot tranche under a signal lag: weights(prices) runs
at lag 0 in gate 1 and lag 1 in gate 2, and at any lag above 0 the portfolio-level fill resets the
copies that did not rebalance (turnover +19% at lag 1, +36% at lag 2 on a 3-copy monthly strategy).
It needs a backtest and an executor that keep one book per copy. See PLAN.md.
"""

import numpy as np
import pandas as pd

from strats.backtest import TRADING_DAYS


def vol_target(
    weights: pd.DataFrame, prices: pd.DataFrame, target: float, lookback: int, max_lev: float
) -> pd.DataFrame:
    """Each row of weights, scaled so the portfolio it describes runs at `target` volatility.

    A row's volatility is the sample std of the last `lookback` daily simple returns of a portfolio
    holding that row's weights, through the last close on or before the row's date, times
    sqrt(252). No later close is read. The row is multiplied by target / volatility, then scaled
    down until its gross exposure (sum of |weight|) is at most max_lev. So the row sets the mix and
    the overlay sets the size. A row with fewer than `lookback` returns before it, or a missing
    return on a symbol it holds, becomes cash.
    """
    returns = prices[weights.columns].pct_change(fill_method=None).to_numpy()
    rows = weights.fillna(0.0).to_numpy(dtype=float)  # int or bool weights must not truncate
    last_close = prices.index.searchsorted(weights.index, side="right") - 1
    scaled = np.zeros_like(rows)
    for i, (end, row) in enumerate(zip(last_close, rows)):
        held, gross = row != 0, np.abs(row).sum()
        if end < lookback or not gross:
            continue  # returns[0] is NaN, so `lookback` returns need end >= lookback
        portfolio = returns[end - lookback + 1 : end + 1, held] @ row[held]
        vol = portfolio.std(ddof=1) * np.sqrt(TRADING_DAYS)
        if np.isnan(vol):
            continue
        scaled[i] = row * min(target / vol if vol else np.inf, max_lev / gross)
    return pd.DataFrame(scaled, index=weights.index, columns=weights.columns)
