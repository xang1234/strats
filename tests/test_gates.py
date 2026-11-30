import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from test_execution import REF, FakeIB, strats_trade, write_trade_config

from strats import backtest, cli, gates
from strats.spec import Spec
from strats.strategies import discover

STRATEGY = """\
from datetime import date

import pandas as pd

from strats.spec import Spec

SPEC = Spec(
    id={id!r},
    source="own",
    url=None,
    published={published},
    in_sample=(date(2011, 1, 3), date(2015, 12, 31)),
    universe=("AAA",),
    rebalance="D",
    signal_lag=1,
    claims={claims!r},
    tolerance={tolerance!r},
    oos_pass={oos_pass!r},
    cost_bps={cost_bps!r},
    claims_window={claims_window},
)


def weights(prices):
{weights}
"""
ALL_IN = "    return pd.DataFrame(1.0, index=prices.index, columns=prices.columns)"


def strategy_source(
    id="dummy",
    published="None",
    claims=None,
    tolerance=None,
    oos_pass=None,
    cost_bps=0.0,
    weights=ALL_IN,
    claims_window="None",
):
    return STRATEGY.format(
        id=id,
        published=published,
        claims=claims or {"cagr": 0.30},
        tolerance=tolerance or {"cagr": 1e-6},
        oos_pass={"years_min": 0.001, **(oos_pass or {"cagr_min": 0.05})},
        cost_bps=cost_bps,
        weights=weights,
        claims_window=claims_window,
    )


# Synthetic closes: +30%/yr through the freeze date, then -50% on the first day after it,
# +100% on the second, and +10%/yr from there. Scoring the wrong window or the wrong lag moves CAGR.
IN_SAMPLE = pd.Timestamp("2011-01-03"), pd.Timestamp("2015-12-31")
FREEZE = pd.Timestamp("2016-06-01")
D1, D2 = pd.Timestamp("2016-06-02"), pd.Timestamp("2016-06-03")
END = pd.Timestamp("2020-12-31")


def years(a, b):
    return (b - a).days / 365.25


def synthetic_prices():
    index = pd.bdate_range("2010-01-01", END)
    at_freeze = 100 * 1.3 ** years(index[0], FREEZE)
    values = [
        100 * 1.3 ** years(index[0], t)
        if t <= FREEZE
        else at_freeze / 2
        if t == D1
        else at_freeze * 1.1 ** years(D2, t)
        for t in index
    ]
    return pd.DataFrame({"AAA": values}, index=index)


# Gate 2 from D1 with signal_lag 1: the first fill is D2's close, then 10%/yr to END.
GATE_2_CAGR = 1.1 ** (years(D2, END) / years(D1, END)) - 1


class Prices:
    """A stand-in for strats.data.load that records what it was asked for."""

    def __init__(self, frame=None):
        self.frame = synthetic_prices() if frame is None else frame
        self.calls = []

    def __call__(self, symbols, start, end):
        self.calls.append((symbols, start, end))
        rows = slice(start and pd.Timestamp(start), end and pd.Timestamp(end))
        return self.frame.loc[rows, list(symbols)]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key, value in {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    root = tmp_path / "research"
    root.mkdir()
    git(root, "init", "-q")
    (root / ".gitignore").write_text("__pycache__/\n")
    return root


def git(root, *args, when=None, authored=None, check=True):
    env = dict(os.environ)
    if when:
        env.update(GIT_COMMITTER_DATE=when, GIT_AUTHOR_DATE=authored or when)
    done = subprocess.run(["git", *args], cwd=root, env=env, check=check, capture_output=True)
    return done.stdout.decode().strip()


def commit(root, day, authored=None):
    git(root, "add", "-A")
    noon = "T12:00:00+00:00"
    git(root, "commit", "-qm", f"on {day}", when=day + noon, authored=authored and authored + noon)


def write(root, **source):
    path = root / "dummy.py"
    path.write_text(strategy_source(**source))
    return path


def load_strategy(path):
    module_spec = importlib.util.spec_from_file_location(f"strategy_{uuid.uuid4().hex}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def ledger_lines(root):
    ledger = root / "ledger" / "dummy.jsonl"
    return ledger.read_text().splitlines() if ledger.exists() else []


# The freeze date


def test_freeze_date_is_the_earliest_commit_holding_the_current_bytes(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    spec = load_strategy(path).SPEC
    assert gates.freeze_date(spec, path) == date(2016, 6, 1)

    write(repo, claims={"cagr": 0.31})
    commit(repo, "2017-03-01")
    assert gates.freeze_date(spec, path) == date(2017, 3, 1)

    write(repo)
    commit(repo, "2018-02-01")
    assert gates.freeze_date(spec, path) == date(2016, 6, 1)


@pytest.mark.parametrize(
    "published, committed, frozen",
    [
        ("date(2016, 6, 1)", "2019-01-02", date(2016, 6, 1)),  # published after in-sample end
        ("date(2014, 1, 2)", "2019-01-02", date(2015, 12, 31)),  # published inside in-sample
        ("None", "2015-06-01", date(2015, 12, 31)),  # committed inside in-sample
    ],
)
def test_freeze_date_is_never_before_the_in_sample_end(repo, published, committed, frozen):
    path = write(repo, published=published)
    commit(repo, committed)

    assert gates.freeze_date(load_strategy(path).SPEC, path) == frozen


def test_freeze_date_is_the_committer_date_not_the_author_date(repo):
    # A rebase keeps the author date; only the committer date says when these bytes landed.
    path = write(repo)
    commit(repo, "2016-06-01", authored="2016-03-01")

    assert gates.freeze_date(load_strategy(path).SPEC, path) == date(2016, 6, 1)


def test_freeze_date_sees_bytes_that_a_merge_resolution_produced(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    git(repo, "checkout", "-qb", "side")
    write(repo, claims={"cagr": 0.31})
    commit(repo, "2016-07-01")
    git(repo, "checkout", "-q", "-")
    write(repo, claims={"cagr": 0.32})
    commit(repo, "2016-08-01")
    git(repo, "merge", "-q", "side", check=False)  # conflicts
    write(repo, claims={"cagr": 0.33})
    commit(repo, "2016-09-01")

    assert gates.freeze_date(load_strategy(path).SPEC, path) == date(2016, 9, 1)


def test_freeze_date_refuses_a_shallow_clone(repo, tmp_path):
    # A depth-1 clone shows only the last commit, which would move the freeze date later.
    write(repo)
    commit(repo, "2016-06-01")
    (repo / "notes.txt").write_text("unrelated\n")
    commit(repo, "2017-01-03")
    clone = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(clone))
    path = clone / "dummy.py"

    with pytest.raises(gates.GateRefused):
        gates.freeze_date(load_strategy(path).SPEC, path)


# Gate 1


def test_gate_1_checks_claims_in_sample_with_the_papers_timing(repo):
    # The spec says signal_lag=1. With that lag the in-sample CAGR would be 0.2998, outside 1e-6.
    path = write(repo)
    commit(repo, "2016-06-01")
    load = Prices()

    line = gates.run_gate(load_strategy(path), 1, load)

    assert line["passed"] is True
    assert line["metrics"]["cagr"] == pytest.approx(0.30, abs=1e-9)
    assert line["metrics"]["years"] == years(*IN_SAMPLE)
    assert load.calls == [(("AAA",), None, date(2015, 12, 31))]
    assert line["spec_sha"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert line["commit"] == git(repo, "rev-parse", "HEAD")
    assert line["frozen_at"] == "2016-06-01"


def test_gate_1_charges_the_specs_cost(repo):
    # 10 bps on the 1.0 bought at the first in-sample close, then a single asset never drifts.
    path = write(repo, cost_bps=10.0)
    commit(repo, "2016-06-01")

    metrics = gates.run_gate(load_strategy(path), 1, Prices())["metrics"]

    span = years(*IN_SAMPLE)
    assert metrics["cagr"] == pytest.approx(1.3 * 0.999 ** (1 / span) - 1, abs=1e-9)
    assert metrics["turnover"] == pytest.approx(1 / span)


# Gate 2


@pytest.mark.parametrize(
    "published, committed", [("None", "2016-06-01"), ("date(2016, 6, 1)", "2019-01-02")]
)
def test_gate_2_scores_only_data_after_the_freeze_with_the_spec_lag(repo, published, committed):
    # Strictly after 2016-06-01 with signal_lag=1, the first held bar is D3: the curve misses the
    # D1 crash and the D2 doubling and earns 10%/yr from D2's close.
    path = write(repo, published=published, oos_pass={"cagr_min": 0.05, "max_dd_min": -0.01})
    commit(repo, committed)

    line = gates.run_gate(load_strategy(path), 2, Prices())

    assert line["frozen_at"] == "2016-06-01"
    assert line["metrics"]["cagr"] == pytest.approx(GATE_2_CAGR)
    assert line["passed"] is True


def test_gate_2_weights_see_history_before_the_freeze(repo):
    # Invested only once 500 closes exist: from full history that is long before the freeze, so
    # the score matches all-in. Given only post-freeze closes, it would sit in cash for 500 days.
    ready = "    return prices.rolling(500).mean().notna().astype(float)"
    path = write(repo, weights=ready)
    commit(repo, "2016-06-01")
    load = Prices()

    line = gates.run_gate(load_strategy(path), 2, load)

    assert line["metrics"]["cagr"] == pytest.approx(GATE_2_CAGR)
    assert load.calls == [(("AAA",), None, None)]


def test_gate_2_fails_when_a_threshold_is_missed(repo):
    path = write(repo, oos_pass={"cagr_min": 0.2})
    commit(repo, "2016-06-01")

    assert gates.run_gate(load_strategy(path), 2, Prices())["passed"] is False


def test_gate_2_refuses_without_two_price_rows_after_the_freeze(repo):
    path = write(repo)
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 2, Prices(synthetic_prices().loc[:D1]))


def test_gate_2_runs_once_per_freeze_date(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    gates.run_gate(load_strategy(path), 2, Prices())

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 2, Prices())
    assert len(ledger_lines(repo)) == 1

    # New rules are a new hypothesis, frozen at their own commit.
    write(repo, oos_pass={"cagr_min": 0.06})
    commit(repo, "2017-01-03")
    assert gates.run_gate(load_strategy(path), 2, Prices())["frozen_at"] == "2017-01-03"


def test_a_premature_gate_2_refuses_and_keeps_its_one_shot(repo):
    path = write(repo, oos_pass={"cagr_min": 0.05, "years_min": 1})
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 2, Prices(synthetic_prices().loc[:"2016-12-30"]))
    assert ledger_lines(repo) == []

    assert gates.run_gate(load_strategy(path), 2, Prices())["passed"] is True


def test_the_first_gate_2_line_decides_and_blank_lines_are_skipped(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)
    gates.run_gate(strategy, 1, Prices())
    passed = gates.run_gate(strategy, 2, Prices())
    assert gates.highest_valid_gate(strategy) == 2

    ledger = repo / "ledger" / "dummy.jsonl"
    ledger.write_text(ledger.read_text() + "\n" + json.dumps({**passed, "passed": False}) + "\n")
    assert gates.highest_valid_gate(strategy) == 2


# Refusals


def test_gate_refuses_a_strategy_file_with_uncommitted_changes(repo):
    path = write(repo)
    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices())

    commit(repo, "2016-06-01")
    path.write_text(path.read_text() + "# tweak\n")
    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices())
    assert not (repo / "ledger").exists()

    commit(repo, "2016-06-02")
    assert gates.run_gate(load_strategy(path), 1, Prices())["passed"] is True


@pytest.mark.parametrize("ignored", [False, True])
def test_gate_refuses_an_untracked_strategy_file_even_with_a_published_date(repo, ignored):
    (repo / ".gitignore").write_text("__pycache__/\n" + ("dummy.py\n" if ignored else ""))
    commit(repo, "2016-06-01")
    path = write(repo, published="date(2016, 6, 1)")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices())
    assert gates.highest_valid_gate(load_strategy(path)) == 0


def test_gate_refuses_other_tracked_changes_but_not_ledger_or_untracked_files(repo):
    path = write(repo)
    (repo / "overlay.py").write_text("SCALE = 1\n")
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)
    gates.run_gate(strategy, 1, Prices())
    commit(repo, "2016-06-02")  # the ledger is now tracked

    (repo / "scratch.txt").write_text("untracked\n")
    assert gates.run_gate(strategy, 1, Prices())["passed"] is True
    assert "ledger" in git(repo, "status", "--porcelain")  # the tracked ledger is now modified
    assert gates.run_gate(strategy, 1, Prices())["passed"] is True

    (repo / "overlay.py").write_text("SCALE = 2\n")
    with pytest.raises(gates.GateRefused):
        gates.run_gate(strategy, 1, Prices())
    assert len(ledger_lines(repo)) == 3


def test_non_finite_metrics_refuse_and_write_nothing(repo, monkeypatch):
    path = write(repo)
    commit(repo, "2016-06-01")
    broken = backtest.Result(pd.Series(dtype=float), 0.3, float("nan"), 0.0, 0.0, 5.0)
    monkeypatch.setattr(gates.backtest, "run", lambda *args: broken)

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices())
    assert ledger_lines(repo) == []


def test_a_backtest_rejection_refuses(repo):
    path = write(repo, weights="    return pd.DataFrame(1.0, index=prices.index, columns=['ZZZ'])")
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices())


# Row stability: live trades the rows a strategy emits on a session's morning, from the closes
# before it plus the session's date unpriced. The gates score the rows full history emits.

# dropna() discards the unpriced session date, so each morning the month so far ends at the last
# close: a new row every day that full history moves to the month's last close.
PROVISIONAL = """\
    closes = prices.dropna()
    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index
    return pd.DataFrame(1.0, index=month_ends, columns=prices.columns)"""
LOOKAHEAD = "    return (prices.shift(-1) > prices).astype(float)"  # tomorrow's close
REWRITES = "    return prices / prices.max()"  # every row moves when a new high arrives
JUMP_LOOKAHEAD = (
    "    return (~prices.shift(-1).div(prices).gt(1.1)).astype(float)"  # cash before a jump
)


@pytest.mark.parametrize(
    "rule", [PROVISIONAL, LOOKAHEAD, REWRITES], ids=["provisional", "lookahead", "rewrites"]
)
def test_a_gate_refuses_rows_that_change_once_later_closes_arrive(repo, monkeypatch, rule):
    path = write(repo, weights=rule)
    commit(repo, "2016-06-01")
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": load_strategy(path)})
    monkeypatch.setitem(sys.modules, "strats.data", types.SimpleNamespace(load=Prices()))

    assert cli.main(["gate", "dummy", "--gate", "1"]) == 2
    assert cli.main(["gate", "dummy", "--gate", "2"]) == 2
    assert ledger_lines(repo) == []


def test_a_gate_refuses_a_lookahead_that_changes_one_row_in_the_whole_window(repo, monkeypatch):
    """A rule that peeks at tomorrow only before a 15% jump differs on one morning; sampling
    mornings would miss it unless that morning happened to be sampled."""
    path = write(repo, tolerance={"cagr": 1.0}, weights=JUMP_LOOKAHEAD)
    commit(repo, "2016-06-01")
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": load_strategy(path)})
    prices = synthetic_prices()
    window = prices.loc[slice(*IN_SAMPLE)]
    for day in window.index[40:400:37]:  # one shock per run
        shocked = prices.copy()
        shocked.loc[day, "AAA"] *= 1.15
        monkeypatch.setitem(sys.modules, "strats.data", types.SimpleNamespace(load=Prices(shocked)))
        assert cli.main(["gate", "dummy", "--gate", "1"]) == 2, day
    assert ledger_lines(repo) == []


def test_rows_equal_to_a_billionth_count_as_the_same_row():
    rows = pd.DataFrame({"AAA": [0.8]}, index=pd.DatetimeIndex(["2016-01-04"]))
    moved = rows + 5e-6  # 0.800005: 2 shares at 10m NAV and $20 a share
    assert gates._rows_differ(rows, rows + 1e-12).sum() == 0
    assert gates._rows_differ(rows, moved).sum() == 1


def test_the_monthly_template_passes_the_row_check(repo):
    # Its month's last close is known once the next session's date is in prices, which is the
    # morning run's unpriced row, so live emits each month-end row on the day backtest.run fills it.
    doc = (Path(__file__).parents[1] / "ADDING_A_PAPER.md").read_text()
    template = doc.split("```python\n")[1].split("```")[0]
    body = template.split("def weights(prices: pd.DataFrame) -> pd.DataFrame:\n")[1]
    path = write(repo, weights=body.rstrip())
    commit(repo, "2016-06-01")

    for gate in gates.GATES:
        assert gates.run_gate(load_strategy(path), gate, Prices())["gate"] == gate


# Validity


def test_editing_the_strategy_file_voids_its_gates(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)
    first = gates.run_gate(strategy, 1, Prices())
    second = gates.run_gate(strategy, 1, Prices())

    assert first["spec_sha"] == second["spec_sha"]
    assert len(ledger_lines(repo)) == 2
    assert gates.highest_valid_gate(strategy) == 1

    write(repo, claims={"cagr": 0.29})
    assert gates.highest_valid_gate(strategy) == 0
    commit(repo, "2017-01-03")
    assert gates.highest_valid_gate(load_strategy(path)) == 0
    assert len(ledger_lines(repo)) == 2

    write(repo)  # the gated bytes again, but uncommitted
    assert gates.highest_valid_gate(strategy) == 0
    commit(repo, "2018-02-01")
    assert gates.highest_valid_gate(strategy) == 1


def test_a_line_whose_freeze_date_moved_is_void(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)
    gates.run_gate(strategy, 1, Prices())
    assert gates.highest_valid_gate(strategy) == 1

    git(repo, "commit", "-q", "--amend", "--no-edit", when="2016-07-01T12:00:00+00:00")
    assert gates.highest_valid_gate(strategy) == 0


def test_highest_valid_gate_needs_each_lower_gate_passing_on_its_latest_run(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)

    gates.run_gate(strategy, 2, Prices())
    assert gates.highest_valid_gate(strategy) == 0

    gates.run_gate(strategy, 1, Prices())
    assert gates.highest_valid_gate(strategy) == 2

    revised = synthetic_prices()
    revised.loc["2015-12-31", "AAA"] *= 2
    assert gates.run_gate(strategy, 1, Prices(revised))["passed"] is False
    assert gates.highest_valid_gate(strategy) == 0


def test_cli_exit_codes_and_status(repo, monkeypatch, capsys):
    path = write(repo, oos_pass={"cagr_min": 0.2})
    commit(repo, "2016-06-01")
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": load_strategy(path)})
    monkeypatch.setitem(sys.modules, "strats.data", types.SimpleNamespace(load=Prices()))

    assert cli.main(["gate", "dummy", "--gate", "1"]) == 0
    assert cli.main(["gate", "dummy", "--gate", "2"]) == 1
    assert cli.main(["gate", "dummy", "--gate", "2"]) == 2
    capsys.readouterr()
    assert cli.main(["status"]) == 0
    assert capsys.readouterr().out == "dummy\tgate 1\n"

    path.write_text(path.read_text() + "# tweak\n")
    assert cli.main(["gate", "dummy", "--gate", "1"]) == 2
    assert cli.main(["gate", "missing", "--gate", "1"]) == 2
    assert len(ledger_lines(repo)) == 2


# The registry


def make_package(tmp_path, monkeypatch, modules):
    name = f"strategies_{uuid.uuid4().hex}"
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text("")
    for module, source in modules.items():
        (tmp_path / name / f"{module}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def test_registry_collects_every_module_by_spec_id(tmp_path, monkeypatch):
    sources = {"a": strategy_source(id="alpha"), "b": strategy_source(id="beta")}

    assert sorted(discover(make_package(tmp_path, monkeypatch, sources))) == ["alpha", "beta"]


def test_registry_rejects_two_modules_with_one_id(tmp_path, monkeypatch):
    sources = {"a": strategy_source(id="same"), "b": strategy_source(id="same")}

    with pytest.raises(ValueError):
        discover(make_package(tmp_path, monkeypatch, sources))


@pytest.mark.parametrize(
    "source",
    [
        strategy_source().replace("def weights", "def signal"),
        strategy_source() + "\nweights = None\n",
        strategy_source().replace("SPEC = Spec(", "SPEC = dict("),
    ],
    ids=["no-weights", "weights-not-callable", "spec-not-a-spec"],
)
def test_registry_rejects_a_module_without_a_spec_and_weights(tmp_path, monkeypatch, source):
    with pytest.raises(TypeError):
        discover(make_package(tmp_path, monkeypatch, {"a": source}))


def test_shipped_strategies_form_a_valid_registry():
    discover()


# The spec

VALID = {
    "id": "faber-gtaa",
    "source": "concretum",
    "url": None,
    "published": None,
    "in_sample": (date(1973, 1, 1), date(2012, 12, 31)),
    "universe": ("SPY", "EFA", "IEF", "VNQ", "DBC"),
    "rebalance": "M",
    "signal_lag": 1,
    "claims": {"sharpe": 0.68, "max_dd": -0.117},
    "tolerance": {"sharpe": 0.1, "max_dd": 0.03},
    "oos_pass": {"sharpe_min": 0.3, "years_min": 3},
    "cost_bps": 5.0,
}
NAN, INF = float("nan"), float("inf")


def test_a_valid_spec_constructs():
    assert Spec(**VALID).id == "faber-gtaa"


@pytest.mark.parametrize(
    "change",
    [
        {"id": "Faber GTAA"},
        {"published": datetime(2013, 2, 1)},
        {"published": date.today() + timedelta(days=1)},
        {"in_sample": (date(2012, 12, 31), date(1973, 1, 1))},
        {"in_sample": (datetime(1973, 1, 1), date(2012, 12, 31))},
        {"universe": ["SPY"]},
        {"universe": ("SPY", "SPY")},
        {"rebalance": "15min"},
        {"signal_lag": -1},
        {"signal_lag": True},
        {"cost_bps": True},
        {"claims": {"alpha": 0.1}, "tolerance": {"alpha": 0.1}},
        {"claims": {"sharpe": NAN, "max_dd": -0.117}},
        {"tolerance": {"sharpe": 0.1}},
        {"tolerance": {"sharpe": INF, "max_dd": 0.03}},
        {"oos_pass": {}},
        {"oos_pass": {"sharpe_above": 0.3}},
        {"oos_pass": {"sharpe_min": 0.3}},
        {"oos_pass": {"sharpe_min": 0.3, "years_min": 0}},
        {"oos_pass": {"sharpe_min": NAN, "years_min": 3}},
        {"oos_pass": {"sharpe_min": 0.3, "years_min": INF}},
        {"cost_bps": -1},
        {"cost_bps": NAN},
    ],
)
def test_an_invalid_spec_is_rejected_at_construction(change):
    with pytest.raises(ValueError):
        Spec(**{**VALID, **change})


def test_spec_rules_cannot_be_edited_after_construction():
    claims = dict(VALID["claims"])
    spec = Spec(**{**VALID, "claims": claims})
    claims["sharpe"] = 9.0

    assert spec.claims["sharpe"] == 0.68
    for rules in (spec.claims, spec.tolerance, spec.oos_pass):
        with pytest.raises(TypeError):
            rules["sharpe"] = 9.0
    assert dataclasses.replace(spec, cost_bps=1.0).claims == spec.claims


def test_claims_reproduce_only_within_tolerance_on_both_sides():
    spec = Spec(**VALID)  # sharpe 0.68 +- 0.1, max_dd -0.117 +- 0.03

    assert spec.reproduces_claims({"sharpe": 0.59, "max_dd": -0.117})
    assert spec.reproduces_claims({"sharpe": 0.77, "max_dd": -0.14})
    assert not spec.reproduces_claims({"sharpe": 0.57, "max_dd": -0.117})
    assert not spec.reproduces_claims({"sharpe": 0.79, "max_dd": -0.117})
    assert not spec.reproduces_claims({"sharpe": 0.68, "max_dd": -0.2})


def test_oos_thresholds_read_min_as_at_least_and_max_as_at_most():
    rules = {"max_dd_min": -0.25, "turnover_max": 2.0, "years_min": 3}
    spec = Spec(**{**VALID, "oos_pass": rules})

    assert spec.passes_oos({"max_dd": -0.20, "turnover": 2.0, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.30, "turnover": 1.0, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.20, "turnover": 2.5, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.20, "turnover": 2.0, "years": 2.9})


def test_an_edit_that_keeps_the_freeze_date_cannot_rerun_gate_2(repo):
    """A published paper's freeze date ignores git, so a comment edit must not buy a second try."""
    path = write(repo, published="date(2016, 6, 1)", oos_pass={"cagr_min": 0.5})
    commit(repo, "2016-06-01")
    assert gates.run_gate(load_strategy(path), 2, Prices())["passed"] is False

    write(repo, published="date(2016, 6, 1)", oos_pass={"cagr_min": 0.01})
    commit(repo, "2017-01-03")
    strategy = load_strategy(path)
    with pytest.raises(gates.GateRefused, match="once per freeze date"):
        gates.run_gate(strategy, 2, Prices())
    gates.run_gate(strategy, 1, Prices())
    assert gates.highest_valid_gate(strategy) == 1


def test_a_gate_runs_the_committed_bytes_not_a_stale_imported_module(repo):
    path = write(repo, oos_pass={"cagr_min": 0.05})
    commit(repo, "2016-06-01")
    stale = load_strategy(path)  # imported before the edit, as in a long-lived notebook
    write(repo, oos_pass={"cagr_min": 9.0})
    commit(repo, "2016-06-02")

    line = gates.run_gate(stale, 2, Prices())
    assert line["passed"] is False
    assert line["spec_sha"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_trade_orders_come_from_the_bytes_the_gates_passed(repo, tmp_path, monkeypatch):
    path = write(repo)  # all in AAA
    stale = load_strategy(path)  # what discover() imported before the file changed
    write(repo, weights=ALL_IN.replace("1.0", "0.5"))
    commit(repo, "2016-06-01")
    passed = {"spec_sha": gates.spec_sha(path), "frozen_at": "2016-06-01", "passed": True}
    (repo / "ledger").mkdir()
    (repo / "ledger" / "dummy.jsonl").write_text(
        "".join(json.dumps({"gate": n, **passed}) + "\n" for n in gates.GATES)
    )
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"dummy": 1.0}, ["AAA"])
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": stale})
    frame = pd.DataFrame({"AAA": 100.0}, index=pd.date_range(end="2026-11-27", periods=5))
    fake = FakeIB()

    assert strats_trade(monkeypatch, fake, lambda symbols, start, end: frame) == 0
    assert fake.open == [("AAA", 500, REF)]  # 0.5 of 100,000 at 100, as the gated file says


def test_trade_refuses_a_sleeve_whose_gated_file_now_has_another_id(repo, tmp_path, monkeypatch):
    path = write(repo)
    stale = load_strategy(path)  # discover() imported id "dummy"
    write(repo, id="renamed")  # then the file became another strategy, whose gates pass
    commit(repo, "2016-06-01")
    passed = {"spec_sha": gates.spec_sha(path), "frozen_at": "2016-06-01", "passed": True}
    (repo / "ledger").mkdir()
    (repo / "ledger" / "renamed.jsonl").write_text(
        "".join(json.dumps({"gate": n, **passed}) + "\n" for n in gates.GATES)
    )
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"dummy": 1.0}, ["AAA"])
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": stale})
    frame = pd.DataFrame({"AAA": 100.0}, index=pd.date_range(end="2026-11-27", periods=5))
    fake = FakeIB()

    assert strats_trade(monkeypatch, fake, lambda symbols, start, end: frame) == 2
    assert fake.open == []


def test_trade_refuses_a_shallow_clone(repo, tmp_path, monkeypatch):
    write(repo)
    commit(repo, "2016-06-01")
    (repo / "notes.txt").write_text("unrelated\n")
    commit(repo, "2017-01-03")
    clone = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(clone))
    monkeypatch.chdir(tmp_path)
    write_trade_config(tmp_path, {"dummy": 1.0}, ["AAA"])
    monkeypatch.setattr(cli, "discover", lambda: {"dummy": load_strategy(clone / "dummy.py")})
    frame = pd.DataFrame({"AAA": 100.0}, index=pd.date_range(end="2026-11-27", periods=5))
    fake = FakeIB()

    assert strats_trade(monkeypatch, fake, lambda symbols, start, end: frame) == 2
    assert fake.open == []


def test_an_untracked_strategy_refuses_when_git_hides_untracked_files(repo):
    git(repo, "config", "status.showUntrackedFiles", "no")
    commit(repo, "2016-06-01")
    path = write(repo, published="date(2016, 6, 1)")

    with pytest.raises(gates.GateRefused, match="untracked"):
        gates.run_gate(load_strategy(path), 1, Prices())


def test_a_premature_gate_2_refuses_before_the_strategy_sees_out_of_sample_data(repo):
    raising = (
        "    if prices.index[-1] > pd.Timestamp('2016-06-01'):\n        raise RuntimeError('peeked')\n"
        + ALL_IN
    )
    path = write(repo, oos_pass={"cagr_min": 0.05, "years_min": 1}, weights=raising)
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused, match="years_min"):
        gates.run_gate(load_strategy(path), 2, Prices(synthetic_prices().loc[:"2016-12-30"]))


def test_a_gate_runs_a_packaged_strategy_with_relative_imports_and_dataclasses(repo, monkeypatch):
    package = f"pkg_{uuid.uuid4().hex}"
    (repo / package).mkdir()
    (repo / package / "__init__.py").write_text("")
    (repo / package / "helper.py").write_text("SCALE = 1.0\n")
    source = "from __future__ import annotations\n\n" + strategy_source().replace(
        "from strats.spec import Spec\n",
        "from dataclasses import dataclass\n\nfrom strats.spec import Spec\n\n"
        "from .helper import SCALE\n\n\n@dataclass\nclass Knob:\n    scale: float = SCALE\n",
    )
    (repo / package / "strat.py").write_text(source)
    commit(repo, "2016-06-01")
    monkeypatch.syspath_prepend(str(repo))
    strategy = importlib.import_module(f"{package}.strat")

    assert gates.run_gate(strategy, 1, Prices())["passed"] is True
    assert gates.highest_valid_gate(strategy) == 1


@pytest.mark.parametrize(
    "frame",
    [
        synthetic_prices().loc["2013-01-02":],  # data starts two years into the claimed sample
        synthetic_prices().loc[:"2015-06-30"],  # data ends half a year before it
        synthetic_prices().loc[:"2010-12-31"],  # no prices inside the window at all
    ],
    ids=["late-start", "early-end", "empty"],
)
def test_gate_1_refuses_prices_that_cover_only_part_of_the_in_sample_window(repo, frame):
    path = write(repo)
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 1, Prices(frame))
    assert ledger_lines(repo) == []


def test_rejected_price_data_refuses_instead_of_crashing(repo):
    path = write(repo)
    commit(repo, "2016-06-01")

    def bad_load(symbols, start, end):
        raise ValueError("AAA: price <= 0 on 2014-03-03")  # what strats.data raises

    with pytest.raises(gates.GateRefused, match="rejected"):
        gates.run_gate(load_strategy(path), 1, bad_load)
    assert ledger_lines(repo) == []


def test_gate_1_checks_claims_on_the_claims_window_and_the_freeze_ignores_it(repo):
    # Claims measured on 2012-2014 at +30%/yr; the rules were designed through 2015-12-31.
    window = "(date(2012, 1, 3), date(2014, 12, 31))"
    path = write(repo, claims={"cagr": 0.30}, tolerance={"cagr": 0.005}, claims_window=window)
    commit(repo, "2016-06-01")
    load = Prices()

    line = gates.run_gate(load_strategy(path), 1, load)
    assert line["passed"] is True
    assert line["metrics"]["years"] == pytest.approx(
        years(pd.Timestamp("2012-01-03"), pd.Timestamp("2014-12-31"))
    )
    assert load.calls[-1][2] == date(2014, 12, 31)
    assert line["frozen_at"] == "2016-06-01"


def test_gate_1_coverage_uses_the_claims_window(repo):
    path = write(repo, claims_window="(date(2013, 1, 2), date(2015, 12, 31))")
    commit(repo, "2016-06-01")
    covered = synthetic_prices().loc["2013-01-02":]  # misses in_sample's start, covers the claims

    assert gates.run_gate(load_strategy(path), 1, Prices(covered))["passed"] is not None


@pytest.mark.parametrize(
    "window",
    [(date(2014, 1, 1), date(2013, 1, 1)), (date(2013, 1, 1),), ("2013-01-01", "2014-01-01")],
)
def test_an_invalid_claims_window_is_rejected(window):
    with pytest.raises(ValueError, match="claims_window"):
        Spec(**{**VALID, "claims_window": window})
