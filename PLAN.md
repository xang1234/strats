# Build plan: paper strategies on IBKR

Goal: one Python repo that turns a published or in-house strategy into IBKR orders. A strategy reaches real money only after it passes gates that were written down before its results were seen. Adding a paper from any source means adding one file.

Reviewed plan: https://claude.ai/artifact/29EDSfXqTW2wzHbYbUvEbH

## Review of the source plan

Keep:
- Target weights as the only format between strategies and the broker.
- Strategy code never imports broker code.
- Offline Parquet data. IBKR is a broker, not a data vendor.
- The four gates, with the post-publication test as the real check.
- Cron-style executor for daily and monthly strategies. No IBC, no containers, no NautilusTrader.
- Clean-room code (Concretum terms ban republishing).

Change:
1. **Volatility targeting (#2) is a transform, not a strategy.** It takes weights and returns weights, and lives in `overlays.py`. Tranching (#4) looked like one but is not: under a signal lag it needs one book per copy (see PR 5). A paper that tests an overlay is a module that applies it to a base, such as `vol_target(buy_and_hold("SPY"))`.
2. **A combination is a new hypothesis.** GTAA with vol targeting was not in either paper. It gets its own spec, its own freeze date, and its own out-of-sample gate. This rule keeps the contract to one function and stops stacking untested combinations.
3. **"Post-publication" must generalise to "post-freeze".** For our own research there is no publication date. The spec records the date its rules were frozen, and that date comes from the git commit that froze it, not from a typed field anyone can edit. Concretum, Alpha Architect, SSRN and in-house ideas then share one gate.
4. **The gates must be enforced by code, not by discipline.** The gate runner refuses to run on a spec with uncommitted changes, and records the spec's hash beside the result. Editing a spec after a gate voids that gate. The executor refuses to trade a sleeve whose gate does not allow the account it is pointed at.
5. **Look-ahead at the close.** A 15:45 MOC order cannot use the 16:00 close that the paper used. The backtest needs a `signal_lag` setting. Gate 1 reproduces with the paper's timing. Gate 2 runs with the timing we can trade, which is a one-day lag or a 15:45 snapshot.
6. **Long SVIX is not the paper's VIX strategy.** SVIX trades only since March 2022, so its backtest needs a synthetic series built from VIX futures. Treat it as an in-house variant with its own spec, not as a replication of #6.
7. **Sleeve capital is missing.** Netting needs to know each sleeve's share of NAV. A portfolio file assigns it.
8. **Gate 4 needs a number.** "Within the backtest's range" becomes a stated predicate, for example the 60-day live tracking error against the backtest stays under X% and the drawdown stays above the backtest's 95th percentile drawdown. A breach sets the sleeve back to paper.
9. **Drop the FINRA 4210 open point for now.** It only matters for the parked intraday papers.

## Data shapes

These four types are the whole contract. Everything else is a function over them.

```python
# strats/spec.py
@dataclass(frozen=True)
class Spec:
    id: str                       # "faber-gtaa", "zarattini-vix-etn", "own-sector-carry"
    source: str                   # "concretum" | "ssrn" | "alpha-architect" | "own" | ...
    url: str | None
    published: date | None        # None for own research; freeze date comes from git
    in_sample: tuple[date, date]
    universe: tuple[str, ...]     # symbols in the data layer's namespace
    rebalance: str                # "M" | "W" | "D"; intraday is out of scope
    signal_lag: int               # bars between signal and fill in gate 2 and live
    claims: dict[str, float]      # {"sharpe": 0.68, "cagr": 0.0605, "max_dd": -0.117}
    tolerance: dict[str, float]   # gate 1 abs tolerance per claim
    oos_pass: dict[str, float]    # gate 2 thresholds, e.g. {"sharpe_min": 0.3}
    cost_bps: float               # per-side cost assumed in backtests

# a strategy module: strats/strategies/faber_gtaa.py
SPEC: Spec
def weights(prices: pd.DataFrame) -> pd.DataFrame: ...  # dates x symbols, rows sum to <= 1 (or a stated leverage cap)

# portfolios/paper.toml, portfolios/live.toml
# [sleeves]  faber-gtaa = 0.6   sector-trend = 0.4

# ledger/<spec-id>.jsonl, one line per gate run
# {"gate": 2, "spec_sha": "...", "commit": "...", "frozen_at": "2026-12-03", "metrics": {...}, "passed": true}
```

The registry is the `strats/strategies/` package itself. Import every module, collect `SPEC` and `weights`. No decorator, no config list. A test fails if two modules share an id or a module lacks either name.

Instrument mapping (symbol to IBKR contract, primary exchange, order type, MOC cutoff) lives in `instruments.toml` and is read only by `execution/`.

## Landing order

| PR | Change | Depends on | Files it may touch |
|----|--------|------------|--------------------|
| 0 | Scaffold | none | `pyproject.toml`, `.gitignore`, `tests/`, `strats/__init__.py` |
| 1 | Data layer | 0 | `strats/data.py`, `tests/test_data.py` |
| 2 | Backtest and metrics | 0 | `strats/backtest.py`, `tests/test_backtest.py` |
| 3 | Spec, registry, gates, ledger | 2 | `strats/spec.py`, `strats/strategies/__init__.py`, `strats/gates.py`, `strats/cli.py`, `ledger/`, `tests/test_gates.py`, `ADDING_A_PAPER.md` |
| 4 | GTAA module, gates 1 and 2 | 1, 3 | `strats/strategies/faber_gtaa.py`, `ledger/faber-gtaa.jsonl` |
| 5 | Overlays and industry trends | 3 | `strats/overlays.py`, `strats/strategies/vol_target_spy.py`, `strats/strategies/industry_trend.py`, `ledger/` |
| 6 | IBKR executor, paper account | 3 | `strats/execution/`, `instruments.toml`, `portfolios/paper.toml` |
| 7 | Fill-vs-cost report (gate 3) | 6 | `strats/execution/report.py` |
| 8 | Live gate and kill switch (gate 4) | 7 | `strats/execution/`, `portfolios/live.toml` |
| 9 | VIX via long SVIX | 1, 3 | `strats/data.py` (synthetic series), `strats/strategies/svix_capped.py` |
| 10 | First non-Concretum paper | 3 | one new file in `strats/strategies/` |

Graph: 1 and 2 are independent after 0. 3 waits for 2. After 3, PRs 4, 5, 6, 9 and 10 are independent of each other. 7 and 8 are serial after 6. PR 6 and PR 8 change how money moves and wait for operator review before merge.

## PR 0. Scaffold

- [ ] Depends on: nothing. Run `git init` first, since the folder is not a repo.
- [ ] Files: `pyproject.toml` (uv, Python 3.12, pandas, pyarrow, numpy, ib_async, pytest, ruff), `.gitignore` (data cache, `.env`), `tests/test_smoke.py`.
- [ ] Change: an installable package `strats` with one passing test.
- [ ] Result: `uv run pytest` and `uv run ruff check` pass.
- [ ] Unit: smoke test imports `strats`.
- [ ] Live: n/a, nothing runs yet.
- [ ] Perf: n/a.

## PR 1. Data layer

- [ ] Depends on: PR 0.
- [ ] Files: `strats/data.py`, `tests/test_data.py`.
- [ ] Change: `load(symbols, start, end) -> DataFrame` of total-return adjusted daily closes. One fetch function per source in a dict keyed by source name. Cache to `data/<source>/<symbol>.parquet`, written to a temp path and renamed. Integrity checks reject missing trading days, zero or negative prices, and one-day moves over 40% without a known split.
- [ ] Result: the GTAA universe (SPY, EFA, IEF, VNQ, DBC, or the spec's choice) loads from cache with no network.
- [ ] Unit: integrity checks flag a planted gap, a planted zero, and a planted 50% jump. A second `load` call makes no network request.
- [ ] Live: fetch the GTAA universe from the chosen vendor, then compare five random dates against the vendor's website by hand once.
- [ ] Perf: n/a for daily ETFs. Record the vendor's rate limit in the fetch function.
- [ ] Open: which vendor. Daily adjusted ETF closes are cheap from Tiingo or Norgate. Pre-ETF history for the GTAA 1972 sample needs index proxies (Ken French, FRED). Pick one vendor; add the second fetcher only when a spec needs it.

## PR 2. Backtest and metrics

- [ ] Depends on: PR 0.
- [ ] Files: `strats/backtest.py`, `tests/test_backtest.py`.
- [ ] Change: `run(weights, prices, cost_bps, signal_lag) -> Result` where returns are `weights.shift(1 + signal_lag) * asset_returns - turnover * cost_bps`. `Result` holds the equity curve and CAGR, Sharpe, max drawdown, turnover.
- [ ] Result: one function, about 40 lines of pandas.
- [ ] Unit: known answers. 100% SPY equals SPY's total return. A constant 60/40 with zero cost matches a hand-computed series. Doubling `cost_bps` lowers returns by exactly the turnover times the cost. Raising `signal_lag` by one shifts the curve by one bar.
- [ ] Live: n/a until a strategy exists.
- [ ] Perf: a 20-symbol, 30-year daily backtest runs in under 1 second. Measure once and note the number.

## PR 3. Spec, registry, gates, ledger

- [ ] Depends on: PR 2.
- [ ] Files: `strats/spec.py`, `strats/strategies/__init__.py`, `strats/gates.py`, `strats/cli.py`, `ledger/.gitkeep`, `tests/test_gates.py`, `ADDING_A_PAPER.md`.
- [ ] Change: `strats gate <id> --gate 1|2` runs the spec's strategy and writes one ledger line. Gate 1 uses the in-sample window and the paper's timing (`signal_lag=0`) and checks claims against tolerance. Gate 2 uses data after the freeze date with the spec's `signal_lag` and checks `oos_pass`. The freeze date is `published` if set, else the date of the first commit that contains the spec's current hash. The runner refuses when the strategy file has uncommitted changes. `strats status` prints each spec's highest valid gate, where a gate is valid only if its `spec_sha` matches the current file.
- [ ] Result: the gate rules from the source plan are enforced by the tool, and a paper from any source goes through the same command.
- [ ] Unit: a dummy spec that passes gate 1 is reported valid. Editing its claims voids the gate. A dirty working tree makes the runner exit non-zero. Two modules with the same id fail the registry test.
- [ ] Live: run `strats gate dummy --gate 1` twice in a scratch repo and see two ledger lines with the same hash.
- [ ] Perf: n/a.

## PR 4. GTAA, gates 1 and 2

- [ ] Depends on: PR 1, PR 3.
- [ ] Files: `strats/strategies/faber_gtaa.py`, `ledger/faber-gtaa.jsonl`.
- [ ] Change: Faber's 10-month SMA rule on five asset classes, monthly. Spec claims come from Concretum's 2026 update (6.05%/yr, Sharpe 0.68, max DD 11.7%), with tolerance and the gate 2 pass rule committed before the first run.
- [ ] Result: two ledger lines, gate 1 and gate 2, each pass or fail.
- [ ] Unit: on a synthetic series that sits above its SMA, the weight is 0.2 per asset. Below the SMA, it is 0 (cash).
- [ ] Live: `strats gate faber-gtaa --gate 1` then `--gate 2` on real data. A gate 1 miss means a code or data bug. Fix and rerun before gate 2. A gate 2 miss means the sleeve does not trade.
- [ ] Perf: n/a.

## PR 5. Overlays and industry trends

- [ ] Depends on: PR 3.
- [ ] Files: `strats/overlays.py`, `strats/strategies/vol_target_spy.py`, `strats/strategies/industry_trend.py`, ledger files.
- [ ] Change: `vol_target(weights, prices, target, lookback, max_lev)` as a weight-to-weight function. Two paper modules, each with its own spec.
- [ ] Tranching was built as `tranche(weights_fn, n)` and removed. A weights transform cannot tranche under a signal lag: the same `weights()` runs at lag 0 in gate 1 and lag 1 in gate 2, and a portfolio-level fill resets the copies that did not rebalance (measured turnover +19% at lag 1, +36% at lag 2). On the monthly equal-weight test it did not lower average turnover either (ratio 1.00 at lag 0). Tranching needs one book per copy in `backtest.run` and in the executor; add both when a paper needs it.
- [ ] Result: #2 and #10 run through gates 1 and 2. #4 tranching is tested as an overlay on GTAA in a separate `own-` spec, since that pairing is new.
- [ ] Unit: `vol_target` on a series with constant realised vol returns constant leverage of `target / vol`, capped at `max_lev`.
- [ ] Live: gates 1 and 2 for both specs.
- [ ] Perf: n/a.

## PR 6. IBKR executor on the paper account (review-gated)

- [ ] Depends on: PR 3.
- [ ] Files: `strats/execution/ibkr.py`, `strats/execution/plan.py`, `instruments.toml`, `portfolios/paper.toml`.
- [ ] Change: `strats trade --portfolio paper [--dry-run]`. It (1) loads sleeves from the portfolio file and drops any whose valid gate is below 2, (2) blends sleeve weights by capital share into one target, (3) reads NAV, positions, and today's open orders tagged `orderRef=strats-<portfolio>-<date>`, (4) computes share deltas against positions plus pending orders, (5) runs `whatIfOrder` on each, (6) submits MOC orders and refuses after the cutoff in `instruments.toml`. `plan.py` is pure: targets, positions, pending in, orders out. `ibkr.py` is the only file that imports `ib_async`.
- [ ] Result: the paper account holds the blended GTAA and sector targets at the next close.
- [ ] Unit: `plan.py` nets two sleeves whose trades cancel to zero orders. With pending orders equal to the deltas, it emits nothing. Rounding never buys more than the cash available.
- [ ] Live: on the IBKR paper account, run `--dry-run`, then a real run before 15:45 ET, then a second real run. The second run submits zero orders. Kill the process between submit and exit and rerun. Still no duplicate orders. Run once at 15:55 and see it refuse.
- [ ] Perf: n/a.
- [ ] Review: operator reviews before merge, since this is the first code that sends orders.

## PR 7. Fill-versus-cost report (gate 3)

- [ ] Depends on: PR 6.
- [ ] Files: `strats/execution/report.py`.
- [ ] Change: `strats report --portfolio paper` pulls executions and commissions, computes realised cost in bps against the closing price, and compares it with each spec's `cost_bps`. Gate 3 passes after N rebalances (state N in the spec) with realised cost at or below the assumed cost. It writes a gate 3 ledger line.
- [ ] Result: evidence that the backtest's cost assumption holds on real fills.
- [ ] Unit: a fixture of three fills at known prices gives the hand-computed bps.
- [ ] Live: run against the paper account after the first month of PR 6.
- [ ] Perf: n/a.

## PR 8. Live account and kill switch (review-gated)

- [ ] Depends on: PR 7.
- [ ] Files: `strats/execution/`, `portfolios/live.toml`.
- [ ] Change: the live portfolio admits only sleeves at gate 3 or above. Each run first checks the gate 4 predicate from the spec. A breach removes the sleeve from the live target, which sells it at the next close, and writes a ledger line that voids gate 4.
- [ ] Result: live trading at small size, with the rollback written as code.
- [ ] Unit: a fabricated equity curve that breaches the drawdown predicate drops the sleeve from the target.
- [ ] Live: first live run at the smallest size, with `--dry-run` reviewed by the operator first.
- [ ] Perf: n/a.
- [ ] Review: operator reviews before merge and before the first live run.

## PR 9. VIX via capped long SVIX

- [ ] Depends on: PR 1, PR 3.
- [ ] Files: a VIX-futures fetcher and synthetic SVIX builder in `strats/data.py`, `strats/strategies/svix_capped.py`.
- [ ] Change: an `own-` spec, since long SVIX with a cap is our variant, not paper #6. A synthetic -1x short-term VIX futures series covers pre-2022 history.
- [ ] Result: gates 1 and 2 on the variant.
- [ ] Unit: the synthetic series tracks real SVIX from March 2022 within a stated daily error.
- [ ] Live: gate 2 run. If it passes, it enters the paper portfolio through PR 6 with no executor change.
- [ ] Perf: n/a.

## PR 10. First paper from another source

- [ ] Depends on: PR 3.
- [ ] Files: exactly one new file in `strats/strategies/`, plus its ledger file.
- [ ] Change: one paper from Alpha Architect, Quantpedia or SSRN that fits the daily contract.
- [ ] Result: proof of the extensibility goal.
- [ ] Unit: the registry test discovers it with no other edit.
- [ ] Live: gates 1 and 2.
- [ ] Verification predicate: `git diff --stat` for this PR lists only the new strategy file and its ledger file. Any other edit means the contract leaked and PR 3 needs fixing.

## Out of scope

- Intraday papers (#3, #11, #14, #15). The contract is daily or slower. Supporting them needs minute data, a long-running process, and a second executor. Revisit only if one shows a positive Sharpe on post-2024 data.
- Single-stock universes needing delisted data (#8, #12).
- A plugin system, a config-driven strategy builder, or a database. The package directory is the registry and the JSONL ledger is the database.

## Still unproven

- The weight-to-weight contract covering tranching and vol targeting is reasoned, not prototyped. PR 5's unit tests are the first check.
- The data vendor choice for PR 1.
- That IBKR's MOC cutoff for Arca-listed ETFs leaves room at 15:45. PR 6's 15:55 refusal test checks our side. IBKR's side needs one real submission near the cutoff on the paper account.
