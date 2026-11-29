"""Long SVIX at a hard cap whenever Concretum's VIX ETN rules say short volatility, else cash.

In-house variant of Zarattini, Aziz and Mele, "The Volatility Edge: A Dual Approach For VIX ETNs
Trading" (2025), written from the rules in the paper and the linked article, not their notebook.

The paper is short volatility in both contango regimes (VIX < VIX3M): at VIX/100 when eVRP (VIX
minus SPY's annualized 10-day realized vol) is positive, at half that otherwise. In backwardation
it is long VXX (eVRP <= 0) or in cash. This variant holds SVIX at CAP in contango and cash
otherwise. It has no long-volatility leg and no VIX/100 sizing, so eVRP decides nothing and the
signal is VIX < VIX3M at the close.

A weights row is a rebalance, and positions drift between rows. A row every day would trade back
to CAP at every close. Rows come only when the drifted SVIX weight is more than BAND from its
target, which covers every signal flip (a jump of CAP) and is the paper's 2% threshold otherwise.
So no target exceeds CAP, and with fills at the row's close the held weight stays within
CAP + BAND. signal_lag 1 adds a day of drift before each fill.
"""

from datetime import date

import pandas as pd

from strats.spec import Spec

CAP = 0.30  # a total SVIX loss costs 30% of the sleeve, about the paper's own max drawdown (-31%)
BAND = 0.02  # the paper's rebalance threshold

SPEC = Spec(
    id="own-svix-capped",
    source="own",
    url="https://concretumgroup.com/automating-a-vix-volatility-strategy-with-python-and-interactive-brokers/",
    published=None,
    # SVIX before 2022-03-30 is synthetic, -1x VIXY daily (strats.data.SPLICES).
    in_sample=(date(2011, 1, 4), date(2026, 11, 27)),
    universe=("SVIX", "^VIX", "^VIX3M"),
    rebalance="D",
    signal_lag=1,  # signal from yesterday's close, filled at today's close
    claims={"cagr": 0.1165, "sharpe": 0.7086, "max_dd": -0.2189},  # our own run, 2026-11-29
    tolerance={"cagr": 0.002, "sharpe": 0.02, "max_dd": 0.005},
    oos_pass={"years_min": 2, "sharpe_min": 0.5, "max_dd_min": -0.30},
    cost_bps=5.0,  # the paper's per-trade cost
)


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    svix = prices["SVIX"]
    short_vol = (prices["^VIX"] < prices["^VIX3M"]) & svix.notna()
    growth = (svix / svix.shift()).fillna(1.0)
    rows, held, last = {}, 0.0, 0.0
    for day, short, g in zip(prices.index, short_vol, growth):
        held = held * g / (1 + held * (g - 1))  # SVIX grows by g, cash stays put
        target = CAP if short else 0.0
        if target != last or abs(held - target) > BAND:  # every flip, and drift past the band
            rows[day], held, last = target, target, target
    return pd.Series(rows, index=pd.DatetimeIndex(list(rows)), dtype=float).to_frame("SVIX")
