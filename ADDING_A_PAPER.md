# Adding a paper

A strategy is one file in `strats/strategies/`. The registry imports every module there, so no other file changes.

1. Copy the template below to `strats/strategies/<name>.py`.
2. Fill in `SPEC`. `claims` are the paper's numbers for `in_sample`. `tolerance` says how close gate 1 must come to each one. `oos_pass` holds the gate 2 thresholds. Write all three before you look at any data after the freeze date.
3. Write `weights(prices)`. Return one row per rebalance, computed only from closes up to that row's date. Row t is filled at close t + `signal_lag`. Weights may sum to less than 1, and the rest is cash at 0%.
4. Commit the file. The gate runner refuses a strategy file with uncommitted changes.
5. Run `uv run strats gate <id> --gate 1`. A miss means a code or data bug, so fix it, commit, and rerun.
6. Run `uv run strats gate <id> --gate 2`. A miss means the strategy does not trade.
7. Commit `ledger/<id>.jsonl`. `uv run strats status` prints each strategy's highest valid gate.

Exit codes are 0 for a pass, 1 when the gate ran and failed, and 2 when it refused to run.

## Metrics

`claims`, `tolerance` and `oos_pass` use the metric names from `strats.backtest.METRICS`.

| Metric | Meaning |
|---|---|
| `cagr` | compound annual growth over calendar years |
| `sharpe` | daily mean over daily std, times √252, with risk-free rate 0 |
| `max_dd` | worst fall from a peak, negative (`-0.117` is an 11.7% drawdown) |
| `turnover` | sum of absolute weight changes per year, buys and sells both counted |
| `years` | calendar length of the scored window |

An `oos_pass` key is `<metric>_min` (at least) or `<metric>_max` (at most). Use `max_dd_min: -0.25` for "drawdown no worse than 25%". `years_min` is required, so gate 2 cannot pass on a few weeks of data.

## The freeze date

Gate 2 scores only data strictly after the freeze date.

- **A paper.** Set `published`. The freeze date is the publication date, and gate 2 is the post-publication test.
- **Our own research.** Set `published=None`. The freeze date is then the committer date of the earliest commit whose copy of the file has the same bytes as the current file. Nobody types it, and nobody can edit it.

Every gate result records `spec_sha`, the sha256 of the strategy file. A result counts only while that hash matches the file. Any edit, a comment included, voids every gate recorded against the old hash. For own research it also moves the freeze date to the commit that made the edit, so out-of-sample data seen before the edit no longer counts. Commit the rules first, then look.

The hash covers only the strategy file. A change to code the file imports, such as an overlay, does not void its gates, so keep a strategy's rules in its own file. A combination of two tested ideas, such as vol targeting on GTAA, is a new hypothesis. It gets its own file with an `own-` id.

## Template

```python
from datetime import date

import pandas as pd

from strats.spec import Spec

SPEC = Spec(
    id="author-strategy",  # lowercase slug, also names ledger/<id>.jsonl
    source="ssrn",  # "concretum" | "ssrn" | "alpha-architect" | "own" | ...
    url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=...",
    published=date(2013, 2, 1),  # None for own research
    in_sample=(date(1973, 1, 1), date(2012, 12, 31)),
    universe=("SPY", "EFA", "IEF", "VNQ", "DBC"),
    rebalance="M",  # "M" | "W" | "D"
    signal_lag=1,  # bars between signal and fill in gate 2 and live
    claims={"cagr": 0.0605, "sharpe": 0.68, "max_dd": -0.117},
    tolerance={"cagr": 0.01, "sharpe": 0.1, "max_dd": 0.03},
    oos_pass={"sharpe_min": 0.3, "max_dd_min": -0.25, "years_min": 3},
    cost_bps=5.0,  # per side
)


def weights(prices: pd.DataFrame) -> pd.DataFrame:
    """Equal weight across the universe, rebalanced at each month's last close."""
    month_ends = prices.groupby(prices.index.to_period("M")).tail(1).index
    return pd.DataFrame(1 / len(prices.columns), index=month_ends, columns=prices.columns)
```
