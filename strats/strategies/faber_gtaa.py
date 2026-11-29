"""Faber's Global Tactical Asset Allocation: five asset classes at 20% each, each held only while
its month-end close is above its 10-month simple moving average, else that 20% sits in cash.

Rules, clean-room from Faber, "A Quantitative Approach to Tactical Asset Allocation" (working
paper May 2006; The Journal of Wealth Management, Spring 2007; SSRN 962461, posted February 2007).
Buy when the monthly price is above its 10-month SMA, sell to cash when below, trade at the
signal day's close, total-return series, equal weight across the five classes. Faber designed it
on 1972-2005, the span of the 2007 exhibits (the 2009 update moved the start to 1973). The
earliest public date is the May 2006 working paper ("originally published in 2006 with results up
to 2005", 2013 update). Its day is not given, so `published` is 31 May 2006, the first date it was
certainly public, and that is the freeze date.

Claims come from Concretum's update (Gabriel, Pagani, Zarattini, "Global Tactical Asset
Allocation: Updated Results and Real-Market Implementation Using Python and IBKR", April 2025,
SSRN 5230603): CAGR 6.05%, Sharpe 0.68, max drawdown 11.7% on daily data, out of sample from 2006
to March 2025. Their setup differs from this module in five ways:
- Bloomberg total-return indices (S&P 500, MSCI EAFE, US 10-year, GSCI, NAREIT), not these ETFs.
  ETF fees (about 0.09% SPY to 0.85% DBC a year) cost about 0.2pp of CAGR while invested, and
  DBC's optimum-yield roll differs from the GSCI's.
- A 200-day SMA at month-end, where Faber uses its monthly equivalent, the 10-month SMA.
- Cash in 90-day T-bills. Ours earns 0%.
- No trading costs. Ours pays cost_bps.
- Their window starts January 2006. DBC lists on 6 February 2006 and gate 1 needs every symbol
  priced within a week of the start, so claims_window starts 1 February 2006. DBC also needs ten
  month-ends for its SMA, so its 20% sits in cash until November 2006.

Cash stays at 0%. No T-bill ETF covers the window (SHV lists January 2007, BIL May 2007), and SHY
holds 1-3 year notes, which lost about 4% in 2022 while this strategy sat mostly in cash. T-bills
returned about 1.5% a year over 2006-2025, and Faber reports the model 70% invested on average,
so 0% cash costs about 0.5pp to 0.7pp of CAGR. The tolerance carries that gap.

Tolerance, set before any backtest. CAGR 1.5pp: about -0.9pp of signed gaps (cash, fees, costs)
plus 0.6pp either way for the SMA rule, DBC versus the GSCI, and the missing January. Sharpe 0.2:
0% cash moves it about -0.07, and the note does not say whether its Sharpe subtracts the T-bill
rate, which moves the comparison about 0.1 either way. Max drawdown 5pp: Concretum's own runs that
differ only in rebalance day span 10.75% to 18%, so a different SMA or commodity index moves it by
several points.

Gate 2, on data after 31 May 2006 with a one-day lag. Sharpe at least 0.4, about one standard
error (1/sqrt(20 years)) below the ~0.6 that Concretum's 0.68 implies with 0% cash. Max drawdown
no worse than 20%, beyond every published GTAA run (9.5% to 18%). At least 10 years of data.
Costs are 5 bps per side for MOC orders on these ETFs: 1-2 bps of IBKR commission plus margin.
"""

from datetime import date

import pandas as pd

from strats.spec import Spec

SPEC = Spec(
    id="faber-gtaa",
    source="ssrn",
    url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=962461",
    published=date(2006, 5, 31),
    in_sample=(date(1972, 1, 1), date(2005, 12, 31)),
    universe=("SPY", "EFA", "IEF", "VNQ", "DBC"),
    rebalance="M",
    signal_lag=1,
    claims={"cagr": 0.0605, "sharpe": 0.68, "max_dd": -0.117},
    tolerance={"cagr": 0.015, "sharpe": 0.2, "max_dd": 0.05},
    oos_pass={"sharpe_min": 0.4, "max_dd_min": -0.20, "years_min": 10},
    cost_bps=5.0,
    claims_window=(date(2006, 2, 1), date(2025, 3, 31)),
)


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    """0.2 in each symbol whose month-end close is above its 10-month SMA, else 0 (cash).

    One row per month's last trading day, from that month's close and earlier ones. A symbol with
    fewer than ten month-end closes stays in cash.
    """
    closes = prices.groupby(prices.index.to_period("M")).tail(1)
    last = closes.index[-1]
    # ponytail: weekdays, not the NYSE calendar. When a month's last weekday is a holiday (Good
    # Friday, Memorial Day on the 31st), its row appears once the next month's first close does.
    if (last + pd.offsets.BDay()).month == last.month:
        closes = closes.iloc[:-1]  # the last month is still trading
    return (closes > closes.rolling(10).mean()) * 0.2
