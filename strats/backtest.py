"""Backtest: target weights and daily closes in, equity curve and metrics out."""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Result:
    equity: pd.Series  # value after each close's trades, from 1.0 of cash before the first
    cagr: float  # -1.0 once equity reaches 0
    sharpe: float  # annualized, risk-free rate 0; 0.0 when daily returns have no variance
    max_dd: float  # most negative equity / running peak - 1, the starting 1.0 included
    turnover: float  # traded fraction of equity per year, buys and sells both counted
    years: float  # calendar span of the backtest


METRICS = tuple(f.name for f in fields(Result) if f.name != "equity")


def run(
    weights: pd.DataFrame, prices: pd.DataFrame, cost_bps: float, signal_lag: int = 0
) -> Result:
    """Backtest over prices.index.

    Each weights row is a rebalance. Row t uses information through close t and trades to its
    target at the close signal_lag bars after the first close on or after t. When several rows
    land on one close, the last one wins. NaN weight is 0. Between rebalances each position, and
    cash (1 - sum of target) at 0%, grows with its own returns, so weights drift. A position is
    worth weight * equity when set, so negative weights are shorts and sums above 1 are leverage.
    A rebalance trades sum |target - drifted weight| of equity and pays cost_bps per side on it.

    Raises ValueError when a nonzero position would trade or be held on a bar without a price.
    """
    for name, frame in (("weights", weights), ("prices", prices)):
        if not (frame.index.is_unique and frame.index.is_monotonic_increasing):
            raise ValueError(f"{name} index must be unique and increasing")
    if len(prices.index) < 2:
        raise ValueError(f"prices need at least 2 rows, got {len(prices.index)}")
    if signal_lag < 0:
        raise ValueError(f"signal_lag must be >= 0, got {signal_lag}")
    unknown = weights.columns.difference(prices.columns)
    if len(unknown):
        raise ValueError(f"weights for symbols without prices: {list(unknown)}")

    targets = weights.reindex(columns=prices.columns).fillna(0.0).to_numpy()
    fill_bars = prices.index.searchsorted(weights.index) + signal_lag
    rebalances = {
        int(bar): target for bar, target in zip(fill_bars, targets) if bar < len(prices.index)
    }
    closes = prices.to_numpy(dtype=float)
    growth = closes[1:] / closes[:-1]
    no_return = np.isnan(growth)
    growth[no_return] = 1.0
    cost = cost_bps / 1e4

    def unpriced(mask: np.ndarray, bar: int) -> ValueError:
        symbols = list(prices.columns[mask])
        return ValueError(
            f"{symbols} has a nonzero position but no price on {prices.index[bar]:%F}"
        )

    equity, traded = np.zeros(len(closes)), np.zeros(len(closes))
    positions, value = np.zeros(closes.shape[1]), 1.0  # positions: value per symbol
    for bar in range(len(closes)):
        if bar:
            stranded = no_return[bar - 1] & (positions != 0)
            if stranded.any():
                raise unpriced(stranded, bar)
            cash = value - positions.sum()
            positions *= growth[bar - 1]
            value = cash + positions.sum()
        if bar in rebalances and value > 0:
            target = rebalances[bar]
            unfillable = (target != 0) & np.isnan(closes[bar])
            if unfillable.any():
                raise unpriced(unfillable, bar)
            traded[bar] = np.abs(target - positions / value).sum()
            value *= 1 - traded[bar] * cost
            positions = target * value
        if value <= 0:
            break  # wiped out: equity stays 0 from this bar on
        equity[bar] = value

    years = (prices.index[-1] - prices.index[0]).days / 365.25
    # The first return is measured from the starting 1.0 of cash, so a trade on the first bar
    # pays its cost into Sharpe as it does into CAGR and drawdown.
    before = np.concatenate([[1.0], equity[1:-1]])
    daily = np.divide(equity[1:], before, out=np.ones(len(equity) - 1), where=before > 0)
    daily -= 1
    mean = daily.mean()
    std = daily.std(ddof=1) if len(daily) > 1 else 0.0
    # ponytail: std within float noise of 0 (relative to the mean, or to 1 near a zero mean) counts as no variance, so a constant return
    # series reads 0.0 instead of a ratio of rounding errors.
    has_variance = std > 1e-12 * max(1.0, abs(mean))
    return Result(
        equity=pd.Series(equity, index=prices.index),
        cagr=equity[-1] ** (1 / years) - 1 if equity[-1] > 0 else -1.0,
        sharpe=mean / std * np.sqrt(TRADING_DAYS) if has_variance else 0.0,
        max_dd=(equity / np.maximum.accumulate(np.maximum(equity, 1.0)) - 1).min(),
        turnover=traded.sum() / years,
        years=years,
    )
