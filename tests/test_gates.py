import hashlib
import importlib.util
import os
import subprocess
import sys
import types
import uuid
from datetime import date

import pandas as pd
import pytest

from strats import cli, gates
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
    cost_bps=0.0,
)


def weights(prices):
    return pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
"""


def strategy_source(id="dummy", published="None", claims=None, tolerance=None, oos_pass=None):
    return STRATEGY.format(
        id=id,
        published=published,
        claims=claims or {"cagr": 0.30},
        tolerance=tolerance or {"cagr": 1e-6},
        oos_pass={"years_min": 0.001, **(oos_pass or {"cagr_min": 0.05})},
    )


# Synthetic closes: +30%/yr through the freeze date, then -50% on the first day after it,
# +100% on the second, and +10%/yr from there. Scoring the wrong window or the wrong lag moves CAGR.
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
    return root


def git(root, *args, when=None):
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when} if when else None
    done = subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)
    return done.stdout.decode().strip()


def commit(root, day):
    git(root, "add", "-A")
    git(root, "commit", "-qm", f"commit on {day}", when=f"{day}T12:00:00+00:00")


def write(root, **source):
    path = root / "dummy.py"
    path.write_text(strategy_source(**source))
    return path


def load_strategy(path):
    module_spec = importlib.util.spec_from_file_location(f"strategy_{uuid.uuid4().hex}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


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


def test_published_date_overrides_the_commit_date(repo):
    path = write(repo, published="date(2014, 1, 2)")
    commit(repo, "2019-01-02")

    assert gates.freeze_date(load_strategy(path).SPEC, path) == date(2014, 1, 2)


def test_gate_1_checks_claims_in_sample_with_the_papers_timing(repo):
    # The spec says signal_lag=1. With that lag the in-sample CAGR would be 0.2998, outside 1e-6.
    path = write(repo)
    commit(repo, "2016-06-01")
    load = Prices()

    line = gates.run_gate(load_strategy(path), 1, load)

    assert line["passed"] is True
    assert line["metrics"]["cagr"] == pytest.approx(0.30, abs=1e-9)
    assert load.calls == [(("AAA",), None, date(2015, 12, 31))]
    assert line["spec_sha"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert line["commit"] == git(repo, "rev-parse", "HEAD")
    assert line["frozen_at"] == "2016-06-01"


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
    assert line["metrics"]["cagr"] == pytest.approx(1.1 ** (years(D2, END) / years(D1, END)) - 1)
    assert line["passed"] is True


def test_gate_2_fails_when_a_threshold_is_missed(repo):
    path = write(repo, oos_pass={"cagr_min": 0.2})
    commit(repo, "2016-06-01")

    assert gates.run_gate(load_strategy(path), 2, Prices())["passed"] is False


def test_gate_2_refuses_without_two_price_rows_after_the_freeze(repo):
    path = write(repo)
    commit(repo, "2016-06-01")

    with pytest.raises(gates.GateRefused):
        gates.run_gate(load_strategy(path), 2, Prices(synthetic_prices().loc[:D1]))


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


def test_editing_the_strategy_file_voids_its_gates(repo):
    path = write(repo)
    commit(repo, "2016-06-01")
    strategy = load_strategy(path)
    first = gates.run_gate(strategy, 1, Prices())
    second = gates.run_gate(strategy, 1, Prices())
    ledger = repo / "ledger" / "dummy.jsonl"

    assert first["spec_sha"] == second["spec_sha"]
    assert len(ledger.read_text().splitlines()) == 2
    assert gates.highest_valid_gate(strategy) == 1

    write(repo, claims={"cagr": 0.29})
    assert gates.highest_valid_gate(strategy) == 0
    commit(repo, "2017-01-03")
    assert gates.highest_valid_gate(load_strategy(path)) == 0
    assert len(ledger.read_text().splitlines()) == 2

    write(repo)
    assert gates.highest_valid_gate(strategy) == 1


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
    capsys.readouterr()
    assert cli.main(["status"]) == 0
    assert capsys.readouterr().out == "dummy\tgate 1\n"

    path.write_text(path.read_text() + "# tweak\n")
    assert cli.main(["gate", "dummy", "--gate", "1"]) == 2
    assert cli.main(["gate", "missing", "--gate", "1"]) == 2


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


def test_registry_rejects_a_module_without_weights(tmp_path, monkeypatch):
    sources = {"a": strategy_source().replace("def weights", "def signal")}

    with pytest.raises(TypeError):
        discover(make_package(tmp_path, monkeypatch, sources))


def test_shipped_strategies_form_a_valid_registry():
    discover()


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


def test_a_valid_spec_constructs():
    assert Spec(**VALID).id == "faber-gtaa"


@pytest.mark.parametrize(
    "change",
    [
        {"id": "Faber GTAA"},
        {"in_sample": (date(2012, 12, 31), date(1973, 1, 1))},
        {"universe": ["SPY"]},
        {"universe": ("SPY", "SPY")},
        {"rebalance": "15min"},
        {"signal_lag": -1},
        {"claims": {"alpha": 0.1}, "tolerance": {"alpha": 0.1}},
        {"tolerance": {"sharpe": 0.1}},
        {"oos_pass": {}},
        {"oos_pass": {"sharpe_above": 0.3}},
        {"oos_pass": {"sharpe_min": 0.3}},
        {"oos_pass": {"sharpe_min": 0.3, "years_min": 0}},
        {"cost_bps": -1},
    ],
)
def test_an_invalid_spec_is_rejected_at_construction(change):
    with pytest.raises(ValueError):
        Spec(**{**VALID, **change})


def test_oos_thresholds_read_min_as_at_least_and_max_as_at_most():
    rules = {"max_dd_min": -0.25, "turnover_max": 2.0, "years_min": 3}
    spec = Spec(**{**VALID, "oos_pass": rules})

    assert spec.passes_oos({"max_dd": -0.20, "turnover": 2.0, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.30, "turnover": 1.0, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.20, "turnover": 2.5, "years": 3})
    assert not spec.passes_oos({"max_dd": -0.20, "turnover": 2.0, "years": 2.9})
