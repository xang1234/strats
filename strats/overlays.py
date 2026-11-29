"""Overlays: functions from target weights to target weights. No I/O."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from strats.backtest import TRADING_DAYS

MONTH = 21  # trading days in a month, for staggering tranches

Weights = Callable[[pd.DataFrame], pd.DataFrame]  # a strategy's weights(prices)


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


def tranche(weights_fn: Weights, n: int) -> Weights:
    """n copies of a monthly strategy, each run with 1/n of equity on its own rebalance days.

    Copy k (k = 0..n-1) is weights_fn on a calendar that runs m = k * 21 // n trading days
    behind: the close of trading day j is labeled with the date of trading day j - m, and the
    first m closes are left out. A strategy that rebalances at each month's last close therefore
    rebalances m trading days after each real month end, reading closes only up to that day. Each
    row moves back to the real date of the close it was computed at. A row dated between closes
    moves to the next close, as backtest.run would fill it.

    Each copy is a sub-portfolio that starts with 1/n of equity and drifts with its own holdings
    between its own rows, so a row trades only the copies that rebalance on it. The result has a
    row on each day any copy rebalances, holding the copies' combined weights. backtest.run
    charges costs on the whole portfolio, which shares them across copies by value. A copy whose
    value reaches 0 (a levered loss) stays in cash, as backtest.run stops a wiped-out portfolio.
    """
    if not 1 <= n <= MONTH:
        raise ValueError(f"n must be 1..{MONTH}, one copy per trading day of a month, got {n}")

    def weights(prices: pd.DataFrame) -> pd.DataFrame:
        days, targets = prices.index, []  # targets[k]: copy k's {bar: weights}
        for k in range(n):
            m = k * MONTH // n  # spread evenly over the month
            if m >= len(days):
                targets.append({})  # too little history for this copy to start
                continue
            rows = weights_fn(prices.iloc[m:].set_axis(days[: len(days) - m]))
            bars = days.searchsorted(rows.index) + m
            rows = rows.reindex(columns=prices.columns).fillna(0.0).to_numpy()
            fits = bars < len(days)
            targets.append(dict(zip(bars[fits], rows[fits])))  # on a shared bar the last row wins

        closes = prices.ffill().to_numpy(dtype=float)
        value, held = np.full(n, 1 / n), np.zeros((n, len(prices.columns)))
        bars, combined = sorted(set().union(*targets)), []
        rebalances = set(bars)
        # Step through every close, not just rebalance bars, so a copy wiped out between its rows
        # stays out even if prices recover before the next row.
        for bar in range(bars[0], bars[-1] + 1) if bars else ():
            if bar > bars[0]:
                growth = np.nan_to_num(closes[bar] / closes[bar - 1], nan=1.0)
                value += (held * (growth - 1)).sum(axis=1)
                held *= growth
                wiped = value <= 0
                value[wiped], held[wiped] = 0.0, 0.0
            if bar not in rebalances:
                continue
            for k, target in enumerate(targets):
                if bar in target:
                    held[k] = target[bar] * value[k]
            total = value.sum()
            combined.append(held.sum(axis=0) / total if total > 0 else np.zeros(held.shape[1]))
        return pd.DataFrame(combined, index=days[bars], columns=prices.columns)

    return weights
