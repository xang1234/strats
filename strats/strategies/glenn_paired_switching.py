"""Glenn's paired switching: hold whichever of SPY and TLT rose more over the last three months.

Source: Lewis A. Glenn, "Simple and Effective Market Timing with Tactical Asset Allocation",
SSRN 2437049, posted 17 May 2014. Rules, from section 2.0 of the paper: on the last trading day
of each month, compare each ETF's adjusted close with its adjusted close mu months earlier. Move
to TLT if and only if TLT's ratio is greater than SPY's; otherwise move to SPY. Hold the position
until the next month's last day. The paper picks mu = 3 months for the highest total return and
the fewest trades, on the 10 years from 2004-01-02 to 2013-12-31. That decade is both the design
window and where the claims were measured, and yfinance covers it (TLT lists 2002-07-30), so no
claims_window is needed.

Claims are Table 1, row kappa = 1 month and mu = 3 months:
- CAGR 14.6%. The paper annualizes over 250 trading days per year (equation 2) and says this
  "slightly underestimates" CAGR. Its 294.1% total return over our calendar years gives 14.7%.
  The 0.1-point gap sits inside the 1-point tolerance, so the claim is the printed number.
- Max drawdown 18.9% (the abstract and text say 18.8%, first reached 2009-04-30).
- 45 trades, each a full-equity buy or sell, so turnover 45 / 10 years = 4.5 per year. A miss
  here means the switching dates differ from the paper's, even if returns happen to match.
The paper reports no Sharpe ratio, so none is claimed.

Choices the paper leaves open:
- "Adjusted closing price mu months earlier" is read as the close at the month-end three
  month-ends back. Table 1 pins this: it gives exactly the paper's 45 trades and 18.9% drawdown,
  where a fixed 63-trading-day lookback gives 57 trades (the first gate 1 line in the ledger).
- Costs: the paper includes unstated "nominal trading costs" and no slippage. We charge 5 bps per
  side, so gate 1 runs about 0.2 points of CAGR below the paper; the tolerance absorbs it.
- Cash: the rule is always fully invested in SPY or TLT and never holds cash, so the backtest's
  0% cash and the paper's T-bill rate (it uses ^IRX only for the Ivy 5 comparison) never differ.
- Months before both ETFs have three month-ends of history emit no row, so nothing is held.

Gate 2 thresholds come from the paper's own case, set before any post-freeze run: the paper
sells this as equity-like return with drawdown "only a third" of SPY's and never above 20% from
any entry date. So a pass needs a drawdown no worse than 25% and a Sharpe (risk-free rate 0) of
at least 0.4, over at least 10 of the 12-plus years since publication, filled one day late.
"""

from datetime import date

import pandas as pd

from strats.spec import Spec

LOOKBACK_MONTHS = 3  # mu

SPEC = Spec(
    id="glenn-paired-switching",
    source="ssrn",
    url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2437049",
    published=date(2014, 5, 17),
    in_sample=(date(2004, 1, 2), date(2013, 12, 31)),
    universe=("SPY", "TLT"),
    rebalance="M",
    signal_lag=1,
    claims={"cagr": 0.146, "max_dd": -0.189, "turnover": 4.5},
    tolerance={"cagr": 0.01, "max_dd": 0.03, "turnover": 0.5},
    oos_pass={"sharpe_min": 0.4, "max_dd_min": -0.25, "years_min": 10},
    cost_bps=5.0,
)


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    """All in TLT at a month's last close when TLT's 3-month gain beats SPY's, else all in SPY."""
    month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index
    closes = prices.loc[month_ends, ["SPY", "TLT"]]
    growth = (closes / closes.shift(LOOKBACK_MONTHS)).dropna()
    tlt = growth["TLT"] > growth["SPY"]
    return pd.DataFrame({"SPY": (~tlt).astype(float), "TLT": tlt.astype(float)})
