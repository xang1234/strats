"""Vectorized backtest: target weights and daily closes in, equity curve and metrics out."""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Result:
    equity: pd.Series
    cagr: float
    sharpe: float  # annualized, risk-free rate 0
    max_dd: float  # most negative equity / running peak - 1
    turnover: float  # sum of |weight change| per year, buys and sells both counted
    years: float  # calendar span of the backtest


METRICS = tuple(f.name for f in fields(Result) if f.name != "equity")


def run(
    weights: pd.DataFrame, prices: pd.DataFrame, cost_bps: float, signal_lag: int = 0
) -> Result:
    """Backtest over prices.index.

    Weights row t uses information through close t and is filled at close t + signal_lag.
    Each row is a rebalance, held until the next row; NaN is 0 and 1 - sum(row) is cash at 0%.
    cost_bps is charged per side on the traded fraction of equity.
    """
    unknown = weights.columns.difference(prices.columns)
    if len(unknown):
        raise ValueError(f"weights for symbols without prices: {list(unknown)}")
    # ponytail: holdings reset to target every bar, so no drift and no drift turnover.
    # Track drifted holdings between rows if a spec's cost estimate depends on it.
    held = (
        weights.fillna(0.0)
        .reindex(prices.index, method="ffill")
        .reindex(columns=prices.columns, fill_value=0.0)
        .shift(1 + signal_lag)
        .fillna(0.0)
    )
    asset_returns = (prices / prices.shift() - 1).fillna(0.0)
    turnover = held.diff().abs().sum(axis=1)
    returns = (held * asset_returns).sum(axis=1) - turnover * cost_bps / 1e4
    equity = (1 + returns).cumprod()
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    period_returns = returns.iloc[1:]
    return Result(
        equity=equity,
        cagr=equity.iloc[-1] ** (1 / years) - 1,
        sharpe=period_returns.mean() / period_returns.std() * np.sqrt(TRADING_DAYS),
        max_dd=(equity / equity.cummax() - 1).min(),
        turnover=turnover.sum() / years,
        years=years,
    )
