"""Pre-registered gates: run a committed strategy against its spec, append the result to its ledger.

Gate 1 reproduces every claim within tolerance on the in-sample window with the paper's timing
(signal_lag 0). Gate 2 meets every oos_pass threshold on data strictly after the freeze date with
the spec's signal_lag. A ledger line counts only while its spec_sha matches the strategy file, so
any edit to the file voids its gates and moves its freeze date to the commit that made the edit.
"""

import hashlib
import json
import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import pandas as pd

from strats import backtest
from strats.spec import Spec

GATES = (1, 2)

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


def freeze_date(spec: Spec, path: Path) -> date:
    """spec.published, else the committer date of the earliest commit holding the file's bytes."""
    if spec.published:
        return spec.published
    blob = _git(path, "hash-object", path.name)
    # --find-object lists the commits that add or remove this blob; the earliest one adds it.
    dates = _git(path, "log", "--format=%cs", f"--find-object={blob}", "--", path.name).split()
    if not dates:
        raise GateRefused(f"no commit holds the current {path.name}; commit it first")
    return date.fromisoformat(min(dates))


def ledger_path(spec: Spec, path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--show-toplevel")) / "ledger" / f"{spec.id}.jsonl"


def run_gate(strategy: ModuleType, gate: int, load: Loader | None = None) -> dict:
    """Run one gate, append its ledger line, and return the line."""
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate}")
    if load is None:
        from strats.data import load  # deferred so callers that inject prices never need it
    spec, path = strategy.SPEC, Path(strategy.__file__)
    if _git(path, "status", "--porcelain", "--", path.name):
        raise GateRefused(f"{path.name} has uncommitted changes; commit it before a gate runs")
    sha, commit, frozen = spec_sha(path), _git(path, "rev-parse", "HEAD"), freeze_date(spec, path)

    if gate == 1:
        start, end = spec.in_sample
        prices = load(spec.universe, None, end)
        window, lag = prices.loc[pd.Timestamp(start) : pd.Timestamp(end)], 0
    else:
        prices = load(spec.universe, None, None)
        window, lag = prices.loc[prices.index > pd.Timestamp(frozen)], spec.signal_lag
    if len(window) < 2:
        raise GateRefused(f"gate {gate} has {len(window)} price rows in its window; it needs 2")

    result = backtest.run(strategy.weights(prices), window, spec.cost_bps, lag)
    metrics = {m: float(getattr(result, m)) for m in backtest.METRICS}
    passed = spec.reproduces_claims(metrics) if gate == 1 else spec.passes_oos(metrics)

    line = {
        "gate": gate,
        "spec_sha": sha,
        "commit": commit,
        "frozen_at": frozen.isoformat(),
        "metrics": metrics,
        "passed": passed,
    }
    ledger = ledger_path(spec, path)
    ledger.parent.mkdir(exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(line) + "\n")
    return line


def highest_valid_gate(strategy: ModuleType) -> int:
    """Highest n such that gates 1..n each passed on their latest run at the current spec_sha."""
    spec, path = strategy.SPEC, Path(strategy.__file__)
    ledger = ledger_path(spec, path)
    if not ledger.exists():
        return 0
    sha = spec_sha(path)
    latest: dict[int, bool] = {}
    for raw in ledger.read_text().splitlines():
        line = json.loads(raw)
        if line["spec_sha"] == sha:
            latest[line["gate"]] = line["passed"]
    n = 0
    while latest.get(n + 1):
        n += 1
    return n
