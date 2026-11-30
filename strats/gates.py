"""Pre-registered gates: run a committed strategy against its spec, append the result to its ledger.

Gate 1 reproduces every claim within tolerance on the claims window (spec.gate_1_window) with the paper's timing
(signal_lag 0), and its latest line decides. Gate 2 meets every oos_pass threshold on data strictly
after the freeze date with the spec's signal_lag. It runs once per freeze date, so its first line
for that date decides, and an edit that keeps the freeze date (any edit to a published paper)
cannot buy a second try. A line counts only while its spec_sha matches the strategy file and its
frozen_at matches the current freeze date, so any edit to the file voids its gates. Before scoring,
a gate replays sessions in its window the way the executor runs on their mornings, and refuses when
those rows differ from full history's: live would trade rows the gate never scored.
Gate 3 lines come from `strats report` (strats.execution.report): realised fill cost at or below
the spec's cost_bps. Like gate 1, the latest line at the current spec_sha decides.
"""

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from strats import backtest
from strats.spec import Spec

GATES = (1, 2)
ONE_SHOT = (2,)  # gates whose first ledger line per freeze date decides, and which never rerun

# load(symbols, start, end) -> daily closes, dates x symbols. None means unbounded.
Loader = Callable[[tuple[str, ...], date | None, date | None], pd.DataFrame]


class GateRefused(Exception):
    """The strategy is not in a state a gate may run on. Nothing was written."""


def spec_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(path: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=path.parent, capture_output=True, text=True, check=False
    )
    if done.returncode:
        raise GateRefused(f"git {args[0]} failed for {path}: {done.stderr.strip()}")
    return done.stdout.strip()


def _uncommitted(path: Path) -> bool:
    """True while the strategy file is untracked, ignored, or differs from HEAD."""
    status = ("status", "--porcelain", "--ignored", "--untracked-files=all", "--", path.name)
    return bool(_git(path, *status))


def freeze_date(spec: Spec, path: Path) -> date:
    """The later of the in-sample end and spec.published, or without published, the committer
    date of the earliest commit holding the file's current bytes."""
    if spec.published:
        return max(spec.published, spec.in_sample[1])
    if _git(path, "rev-parse", "--is-shallow-repository") == "true":
        raise GateRefused("shallow clone hides the commits that froze the spec; fetch full history")
    blob = _git(path, "hash-object", path.name)
    # --find-object lists the commits that add or remove this blob; -m diffs each merge against
    # every parent, so a merge whose resolution produced these bytes is listed too.
    log = ("log", "-m", "--format=%cs", f"--find-object={blob}", "--", path.name)
    dates = _git(path, *log).split()
    if not dates:
        raise GateRefused(f"no commit holds the current {path.name}; commit it first")
    return max(date.fromisoformat(min(dates)), spec.in_sample[1])


def ledger_path(spec: Spec, path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--show-toplevel")) / "ledger" / f"{spec.id}.jsonl"


def _ledger_lines(ledger: Path) -> list[dict]:
    if not ledger.exists():
        return []
    return [json.loads(raw) for raw in ledger.read_text().splitlines() if raw.strip()]


def _append(ledger: Path, line: dict) -> None:
    ledger.parent.mkdir(exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(line, allow_nan=False) + "\n")


def _require_committed(path: Path) -> None:
    """Refuse unless the strategy file and every tracked file outside ledger/ match HEAD, so the
    recorded commit reproduces the result."""
    if _uncommitted(path):
        raise GateRefused(f"{path.name} is untracked or has uncommitted changes; commit it first")
    if dirty := _git(path, "status", "--porcelain", "-uno", "--", ":(top)", ":(top,exclude)ledger"):
        raise GateRefused(f"tracked files have uncommitted changes; commit them first:\n{dirty}")


def _load_exact(strategy: ModuleType, source: bytes) -> ModuleType:
    """A fresh copy of the strategy module from exactly these bytes, so the code run is the code
    hashed even when an older copy is cached. It keeps the module's name and package, so relative
    imports and dataclasses work, and it replaces the cached copy in sys.modules."""
    name, path = strategy.__name__, strategy.__file__
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(source, path, "exec"), module.__dict__)  # noqa: S102 - the hashed bytes
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


COVERAGE_SLACK = pd.Timedelta(days=7)  # holidays and weekends at the window's edges


def _require_coverage(window: pd.DataFrame, spec: Spec) -> None:
    """Gate 1 must replicate the whole claimed sample, not whatever history the data source has."""
    start, end = (pd.Timestamp(d) for d in spec.gate_1_window)
    firsts = {s: window[s].first_valid_index() for s in spec.universe}
    late = {
        s: f"{d:%F}" if d is not None else "none"
        for s, d in firsts.items()
        if d is None or d > start + COVERAGE_SLACK
    }
    if late or window.index[-1] < end - COVERAGE_SLACK:
        raise GateRefused(
            f"prices do not cover the claims window {start:%F}..{end:%F}: first prices "
            f"{late or 'ok'}, last {window.index[-1]:%F}. Use a source with the full history, "
            "or set claims_window to a published result our data covers."
        )


def rows_known(strategy: ModuleType, prices: pd.DataFrame, session) -> pd.DataFrame:
    """The strategy's rows through prices' last close, on the morning of session.

    The strategy runs on prices plus session's date with no close yet: the price row backtest.run
    fills a signal_lag 1 row at. A rule that needs the next session's date to know a period ended,
    like GTAA's month end before Memorial Day, then emits the row the backtest fills today.
    """
    dates = prices.index.append(pd.DatetimeIndex([session]))
    return strategy.weights(prices.reindex(dates)).loc[: prices.index[-1]]


def _rows_differ(live: pd.DataFrame, scored: pd.DataFrame) -> pd.Series:
    """Per date of either frame, whether the two disagree: a row only one has (a row is a
    rebalance), or weights further apart than float roundoff. NaN reads as 0, columns align."""
    dates, columns = live.index.union(scored.index), live.columns.union(scored.columns)
    a, b = (f.reindex(index=dates, columns=columns).fillna(0.0) for f in (live, scored))
    differ = ~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=0.0, atol=1e-9).all(axis=1)
    return pd.Series(differ | (dates.isin(live.index) != dates.isin(scored.index)), index=dates)


def _require_stable_rows(
    strategy: ModuleType, prices: pd.DataFrame, window: pd.DataFrame, rows: pd.DataFrame
) -> None:
    """Refuse unless every morning run in window emits, row for row, what full history does
    through the close before it. Live trades the morning run's rows and the gate scores full
    history's, so a row that changes, appears or vanishes once later closes arrive (a provisional
    current-month row, a lookahead, a rule that rewrites older rows) would trade what the gate
    never scored. Raw rows are compared, so a rule whose changed rows happen to trade the same
    still refuses, and the window's last close, which no morning in window follows, is unchecked.
    """
    # ponytail: one weights() run per session, about 6 min for a 90 ms strategy over 18 years.
    # Sample sessions if that bites, at the cost of missing a row that changes between samples.
    for session in window.index[window.index > prices.index[0]]:  # each needs a close before it
        before = prices.loc[prices.index < session]
        differ = _rows_differ(rows_known(strategy, before, session), rows.loc[: before.index[-1]])
        if differ.any():
            raise GateRefused(
                f"the run on the morning of {session:%F} emits other rows through "
                f"{before.index[-1]:%F} than full history does, on "
                f"{', '.join(f'{d:%F}' for d in differ.index[differ][:5])}, so live would trade "
                "rows this gate never scored. A row must not change, appear or vanish once later "
                "closes arrive."
            )


def run_gate(strategy: ModuleType, gate: int, load: Loader | None = None) -> dict:
    """Run one gate, append its ledger line, and return the line."""
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate}")
    if load is None:
        from strats.data import load  # deferred so callers that inject prices never need it
    path = Path(strategy.__file__)
    _require_committed(path)
    source = path.read_bytes()
    strategy = _load_exact(strategy, source)
    spec, sha = strategy.SPEC, hashlib.sha256(source).hexdigest()
    commit, frozen = _git(path, "rev-parse", "HEAD"), freeze_date(spec, path)
    ledger = ledger_path(spec, path)
    if gate in ONE_SHOT and any(
        line["gate"] == gate and line["frozen_at"] == frozen.isoformat()
        for line in _ledger_lines(ledger)
    ):
        raise GateRefused(
            f"gate {gate} already ran for {spec.id} frozen at {frozen}; it runs once per freeze "
            "date, so a changed hypothesis needs a new id or a later freeze"
        )

    try:
        prices = load(spec.universe, None, spec.gate_1_window[1] if gate == 1 else None)
    except ValueError as bad:  # strats.data.DataIntegrityError and other rejected data
        raise GateRefused(f"prices for {spec.id} were rejected: {bad}") from bad
    if gate == 1:
        start, end = spec.gate_1_window
        window, lag = prices.loc[pd.Timestamp(start) : pd.Timestamp(end)], 0
    else:
        window, lag = prices.loc[prices.index > pd.Timestamp(frozen)], spec.signal_lag
    if len(window) < 2:
        raise GateRefused(f"gate {gate} has {len(window)} price rows in its window; it needs 2")
    if gate == 1:
        _require_coverage(window, spec)
    years = (window.index[-1] - window.index[0]).days / 365.25
    if gate == 2 and years < spec.oos_pass["years_min"]:
        # Checked before weights() runs, so a premature run never touches out-of-sample data.
        raise GateRefused(
            f"gate 2 has {years:.2f} years after {frozen}, below years_min "
            f"{spec.oos_pass['years_min']}; wait for more data"
        )

    try:
        rows = strategy.weights(prices)
        result = backtest.run(rows, window, spec.cost_bps, lag)  # rejects unsorted rows first
        _require_stable_rows(strategy, prices, window, rows)
    except ValueError as invalid:
        raise GateRefused(f"backtest rejected {spec.id}: {invalid}") from invalid
    metrics = {m: float(getattr(result, m)) for m in backtest.METRICS}
    if not all(math.isfinite(v) for v in metrics.values()):
        raise GateRefused(f"non-finite metrics {metrics}")
    passed = spec.reproduces_claims(metrics) if gate == 1 else spec.passes_oos(metrics)

    line = {
        "gate": gate,
        "spec_sha": sha,
        "commit": commit,
        "frozen_at": frozen.isoformat(),
        "metrics": metrics,
        "passed": passed,
    }
    _append(ledger, line)
    return line


def record_gate_3(strategy: ModuleType, metrics: dict, passed: bool) -> dict | None:
    """Append a gate 3 line for the strategy file as committed and return it. Returns None when the
    latest gate 3 line at its spec_sha and freeze date holds these metrics and verdict, so a rerun
    on the same fills appends nothing. Refuses like run_gate while files are uncommitted."""
    path = Path(strategy.__file__)
    _require_committed(path)
    spec, sha = strategy.SPEC, spec_sha(path)
    frozen, ledger = freeze_date(spec, path).isoformat(), ledger_path(spec, path)
    same = [
        (line["metrics"], line["passed"])
        for line in _ledger_lines(ledger)
        if (line["gate"], line["spec_sha"], line["frozen_at"]) == (3, sha, frozen)
    ]
    if same and same[-1] == (metrics, passed):
        return None
    line = {
        "gate": 3,
        "spec_sha": sha,
        "commit": _git(path, "rev-parse", "HEAD"),
        "frozen_at": frozen,
        "metrics": metrics,
        "passed": passed,
    }
    _append(ledger, line)
    return line


def highest_valid_gate(strategy: ModuleType) -> int:
    """Highest n such that gates 1..n each passed at the current spec_sha and freeze date.

    0 while the strategy file is untracked or has uncommitted changes.
    """
    return validated(strategy)[0]


def validated(strategy: ModuleType) -> tuple[int, ModuleType]:
    """highest_valid_gate, and the module loaded from exactly the bytes it hashed, so a caller runs
    the code those gates passed rather than a copy imported earlier. At gate 0, strategy itself."""
    path = Path(strategy.__file__)
    if _uncommitted(path):
        return 0, strategy
    source = path.read_bytes()
    strategy = _load_exact(strategy, source)
    spec, sha = strategy.SPEC, hashlib.sha256(source).hexdigest()
    frozen = freeze_date(spec, path).isoformat()
    deciding: dict[int, dict] = {}
    for line in _ledger_lines(ledger_path(spec, path)):
        if line["frozen_at"] != frozen:
            continue
        if line["gate"] in ONE_SHOT:
            deciding.setdefault(line["gate"], line)  # the first line for this freeze decides
        elif line["spec_sha"] == sha:
            deciding[line["gate"]] = line  # the latest line at this spec_sha decides
    n = 0
    while (line := deciding.get(n + 1)) and line["passed"] and line["spec_sha"] == sha:
        n += 1
    return n, strategy
