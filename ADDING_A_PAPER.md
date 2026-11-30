# Adding a paper

A strategy is one file in `strats/strategies/`. The registry imports every module there, so no other file changes.

1. Copy the template below to `strats/strategies/<name>.py`.
2. Fill in `SPEC`. `in_sample` is the data the rules were designed on, and it sets the freeze date. `claims` are the paper's numbers for `in_sample`, or for `claims_window` when you set one. Use `claims_window` when the result you can reproduce was measured somewhere else: a later update of the paper, or a stretch our data covers (yfinance ETFs start between 1993 and 2006). Gate 1 checks the claims there, and the freeze date ignores it. `tolerance` says how close gate 1 must come to each one. `oos_pass` holds the gate 2 thresholds. Write all three before you look at any data after the freeze date.
3. Write `weights(prices)`. Return one row per rebalance, computed only from closes up to that row's date. Row t is filled at close t + `signal_lag` bars. Between rows each position drifts with its own returns, so emit a row every day for a daily rebalance. Weights may sum to less than 1, and the rest is cash at 0%. A nonzero weight on a symbol with no price that day (before listing, a gap, after delisting) makes the gate refuse. Each morning the executor runs `weights` on the closes so far plus that session's date with no close, and trades its rows through the last close. Every gate replays such mornings across its window and refuses when their rows differ from the rows of a run on the whole history, so a row must not change, appear or vanish once later closes arrive. The template knows a month ended when the next date in `prices` is in a new month; dropping the unpriced date instead makes every morning's run end its month at yesterday's close.
4. Commit the file. The gate runner refuses while the strategy file is untracked, while any tracked file outside `ledger/` has uncommitted changes, and, for a strategy without `published`, in a shallow clone, since its freeze date comes from git history.
5. Run `uv run strats gate <id> --gate 1`. A miss means a code or data bug, so fix it, commit, and rerun. The latest gate 1 line decides.
6. Run `uv run strats gate <id> --gate 2` once `years_min` years of data exist after the freeze date. An earlier run refuses and writes nothing. Gate 2 runs once per freeze date: the first line decides, and a second run refuses, even after an edit. A miss means the strategy does not trade. For own research an edit moves the freeze date, so the new version gets its own test on later data. A published paper's freeze date never moves, so a changed version of it needs a new `id`, and its history shows in the ledger.
7. Commit `ledger/<id>.jsonl`. `uv run strats status` prints each strategy's highest valid gate, and 0 for a strategy whose file has uncommitted changes.
8. Once the sleeve trades on paper, run `uv run strats report --portfolio paper` every trading day after the close and before midnight New York time, and commit `ledger/fills/paper.jsonl` and `ledger/<id>.jsonl`. By default TWS and IB Gateway serve only the day's executions (TWS keeps up to 7 days when its Trade Log is set to show them), so a missed evening can lose that day's fills, and the fills file is the record. A run exits 2 while a fill still waits for its commission report; rerun it that evening. Each fill costs its distance from the session's official close, signed so that a worse price costs more, plus its commission, in bps of its notional. Gate 3 passes once the sleeve has `MIN_DAYS` (in `strats/execution/report.py`) rebalance days of fills and their notional-weighted cost is at most `cost_bps`. A fill belongs to the one sleeve whose universe holds its symbol, so the report refuses a portfolio where two sleeves at gate 2 or above trade one symbol.

Exit codes are 0 for a pass, 1 when the gate ran and failed, and 2 when it refused and wrote nothing.

## Metrics

`claims`, `tolerance` and `oos_pass` use the metric names from `strats.backtest.METRICS`.

| Metric | Meaning |
|---|---|
| `cagr` | compound annual growth over calendar years |
| `sharpe` | daily mean over daily std, times √252, with risk-free rate 0; 0.0 without variance |
| `max_dd` | worst fall from a peak, negative (`-0.117` is an 11.7% drawdown) |
| `turnover` | traded fraction of equity per year, `sum |target - drifted weight|`, buys and sells both counted |
| `years` | calendar length of the scored window |

An `oos_pass` key is `<metric>_min` (at least) or `<metric>_max` (at most). Use `max_dd_min: -0.25` for "drawdown no worse than 25%". `years_min` is required, and gate 2 refuses to run on a shorter window, so it cannot spend its one run on a few weeks of data. Every number in a spec must be finite, and the runner refuses to record a non-finite metric.

## The freeze date

Gate 2 scores only data strictly after the freeze date:

```
freeze = max(published if set, else the earliest commit date of the file's bytes, in_sample end)
```

- **A paper.** Set `published`, a `date` no later than today. Gate 2 is the post-publication test.
- **Our own research.** Set `published=None`. The date is the committer date of the earliest commit whose copy of the file has the same bytes as the current file, merges included. Nobody types it, and nobody can edit it.
- **Either way**, the freeze is never before the in-sample end, so gate 2 never scores data the claims were fitted on.

Every gate result records `spec_sha`, the sha256 of the strategy file, and `frozen_at`. A result counts only while both match the current file and freeze date. Any edit, a comment included, voids every gate recorded against the old hash. For own research it also moves the freeze date to the commit that made the edit, so out-of-sample data seen before the edit no longer counts. Rewriting the history that froze the file voids its gates too. Commit the rules first, then look.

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
