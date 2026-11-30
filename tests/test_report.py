import json
import types
from datetime import UTC, date, datetime, time

import pandas as pd
import pytest
from test_execution import INSTRUMENTS, NY, listing, write_trade_config
from test_gates import commit, load_strategy, strategy_source

from strats import cli, data, gates
from strats.execution import ibkr

DAYS = [date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 27)]  # Thanksgiving closed
MONDAY = date(2026, 11, 30)
OFFICIAL = pd.DataFrame({"SPY": 500.0, "IEF": 100.0, "TLT": 90.0}, index=pd.DatetimeIndex(DAYS))
# Dividend-adjusted closes sit below the official ones; a fill is priced against the official.
ADJUSTED = OFFICIAL * 0.99


def ib_fill(exec_id, symbol, shares, price, day, commission=1.0, portfolio="paper"):
    """An ib_async Fill as IB.fills() holds it. commission None: its report has not arrived, so
    ib_async's empty one is still there."""
    execution = types.SimpleNamespace(
        execId=exec_id,
        time=datetime.combine(day, time(21), UTC),
        side="BOT" if shares > 0 else "SLD",
        shares=float(abs(shares)),
        price=price,
        orderRef=ibkr.order_ref(portfolio, day),
    )
    report = types.SimpleNamespace(execId="", commission=0.0, currency="")
    if commission is not None:
        report = types.SimpleNamespace(execId=exec_id, commission=commission, currency="USD")
    contract = types.SimpleNamespace(
        symbol=symbol, secType="STK", currency="USD", conId=listing(symbol)
    )
    return types.SimpleNamespace(contract=contract, execution=execution, commissionReport=report)


def paper(repo, monkeypatch, sleeves, passed=(1, 2)):
    """Run from repo with each sleeve id -> (universe, cost_bps) committed as a strategy whose gates
    in passed passed, in portfolios/paper.toml at an equal share."""
    paths = {}
    for sleeve_id, (universe, cost) in sleeves.items():
        paths[sleeve_id] = repo / f"{sleeve_id}.py"
        source = strategy_source(id=sleeve_id, cost_bps=cost).replace('("AAA",)', repr(universe))
        paths[sleeve_id].write_text(source)
    commit(repo, "2016-06-01")
    for sleeve_id, path in paths.items():
        line = {"spec_sha": gates.spec_sha(path), "frozen_at": "2016-06-01", "passed": True}
        (repo / "ledger").mkdir(exist_ok=True)
        (repo / "ledger" / f"{sleeve_id}.jsonl").write_text(
            "".join(json.dumps({"gate": n, **line}) + "\n" for n in passed)
        )
    monkeypatch.chdir(repo)
    write_trade_config(repo, {s: 1 / len(sleeves) for s in sleeves}, ["SPY", "IEF", "TLT"])
    monkeypatch.setattr(cli, "discover", lambda: {s: load_strategy(p) for s, p in paths.items()})
    return paths


def strats_report(monkeypatch, today=MONDAY):
    """`strats report --portfolio paper` on New York date today, with data.load serving official
    or adjusted closes by source."""

    def load(symbols, start, end, source="yfinance"):
        frame = {"yfinance": ADJUSTED, "yfinance-close": OFFICIAL}[source]
        return frame.loc[pd.Timestamp(start) : pd.Timestamp(end), list(symbols)]

    monkeypatch.setattr(data, "load", load)
    at = datetime.combine(today, time(18), NY)
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=at.astimezone))
    return cli.main(["report", "--portfolio", "paper"])


def gate_3_lines(repo, sleeve_id):
    lines = (repo / "ledger" / f"{sleeve_id}.jsonl").read_text().splitlines()
    return [line for line in map(json.loads, lines) if line["gate"] == 3]


def fills_file(repo):
    return repo / "ledger" / "fills" / "paper.jsonl"


# A buy at the close paying 5.00 on 50,000 is 1 bp. A sell 0.10 under a 100.00 close is 10 bps,
# plus 0.999 on 9,990 is 11. A buy 1.00 over a 500.00 close with no commission is 20. Weighted by
# notional: (50,000 * 1 + 9,990 * 11 + 20,040 * 20) / 80,030 = 560,690 / 80,030.
THREE_FILLS = [
    ("e1", "SPY", 100, 500.00, DAYS[0], 5.00),
    ("e2", "IEF", -100, 99.90, DAYS[1], 0.999),
    ("e3", "SPY", 40, 501.00, DAYS[2], 0.0),
]
HAND_WORKED_BPS = 560_690 / 80_030  # 7.0060


@pytest.mark.parametrize(("cost_bps", "passed", "gate"), [(10.0, True, 3), (7.0, False, 2)])
def test_gate_3_compares_the_hand_worked_cost_with_cost_bps(
    repo, tws, monkeypatch, cost_bps, passed, gate
):
    paths = paper(repo, monkeypatch, {"a": (("SPY", "IEF"), cost_bps)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]

    assert strats_report(monkeypatch) == 0
    [line] = gate_3_lines(repo, "a")
    assert line["metrics"] == {
        "days": 3,
        "fills": 3,
        "notional": 80_030.0,
        "realised_bps": pytest.approx(HAND_WORKED_BPS, abs=1e-9),
    }
    assert line["passed"] is passed
    assert line["spec_sha"] == gates.spec_sha(paths["a"]) and line["frozen_at"] == "2016-06-01"
    assert gates.highest_valid_gate(load_strategy(paths["a"])) == gate


def test_gate_3_counts_only_above_a_valid_gate_2(repo, tws, monkeypatch):
    paths = paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)}, passed=(1,))
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]

    assert strats_report(monkeypatch) == 0
    assert gate_3_lines(repo, "a") == []  # gate 1 alone: no gate 3 line

    line = {"spec_sha": gates.spec_sha(paths["a"]), "frozen_at": "2016-06-01", "passed": True}
    with (repo / "ledger" / "a.jsonl").open("a") as f:
        f.write(json.dumps({"gate": 3, **line}) + "\n")
    assert gates.highest_valid_gate(load_strategy(paths["a"])) == 1
    with (repo / "ledger" / "a.jsonl").open("a") as f:
        f.write(json.dumps({"gate": 2, **line}) + "\n")
    assert gates.highest_valid_gate(load_strategy(paths["a"])) == 3


def test_fills_go_to_the_sleeve_whose_universe_holds_their_symbol(repo, tws, monkeypatch, capsys):
    paper(repo, monkeypatch, {"a": (("SPY",), 10.0), "b": (("IEF",), 10.0)})
    tws.executions = [
        *(ib_fill(f"s{i}", "SPY", 10, 501.0, day, 0.0) for i, day in enumerate(DAYS)),  # 20 bps
        *(ib_fill(f"i{i}", "IEF", -10, 99.0, day, 0.0) for i, day in enumerate(DAYS)),  # 100 bps
        ib_fill("t", "TLT", 10, 90.0, DAYS[0]),  # no sleeve trades TLT
        ib_fill("x", "SPY", 10, 600.0, DAYS[0], portfolio="paper-x"),  # another portfolio's
    ]

    assert strats_report(monkeypatch) == 0
    [a], [b] = gate_3_lines(repo, "a"), gate_3_lines(repo, "b")
    assert (a["metrics"]["fills"], a["metrics"]["realised_bps"]) == (3, pytest.approx(20.0))
    assert (b["metrics"]["fills"], b["metrics"]["realised_bps"]) == (3, pytest.approx(100.0))
    assert (a["passed"], b["passed"]) == (False, False)
    assert "{'TLT': 1}" in capsys.readouterr().out
    saved = [json.loads(raw)["exec_id"] for raw in fills_file(repo).read_text().splitlines()]
    assert sorted(saved) == ["i0", "i1", "i2", "s0", "s1", "s2", "t"]


def test_two_sleeves_trading_one_symbol_refuse_once_the_fills_are_saved(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0), "b": (("SPY",), 10.0)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]

    assert strats_report(monkeypatch) == 2
    assert len(fills_file(repo).read_text().splitlines()) == 3
    assert gate_3_lines(repo, "a") == gate_3_lines(repo, "b") == []


def test_a_rerun_saves_each_execution_once_and_never_rewrites_a_line(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS[:2]]
    assert strats_report(monkeypatch) == 0
    first = fills_file(repo).read_text()

    tws.executions = [ib_fill(*f) for f in THREE_FILLS]  # TWS still serves the first two
    assert strats_report(monkeypatch) == 0
    second = fills_file(repo).read_text()
    assert second.startswith(first) and len(second.splitlines()) == 3
    assert len(gate_3_lines(repo, "a")) == 1

    assert strats_report(monkeypatch) == 0  # the same fills again: nothing new to record
    assert fills_file(repo).read_text() == second and len(gate_3_lines(repo, "a")) == 1


def test_a_fill_is_saved_only_once_its_commission_report_is_in(repo, tws, monkeypatch, capsys):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    pending = [*THREE_FILLS[:2], (*THREE_FILLS[2][:5], None)]
    tws.executions = [ib_fill(*f) for f in pending]
    assert strats_report(monkeypatch) == 2  # exits non-zero so a scheduled run is noticed
    assert "rerun for ['e3']" in capsys.readouterr().out
    assert gate_3_lines(repo, "a") == []  # two days, not three
    first = fills_file(repo).read_text()

    tws.executions = [ib_fill(*f) for f in THREE_FILLS]
    assert strats_report(monkeypatch) == 0
    saved = fills_file(repo).read_text()
    assert saved.startswith(first) and json.loads(saved.splitlines()[-1])["commission"] == 0.0
    assert gate_3_lines(repo, "a")[0]["metrics"]["realised_bps"] == pytest.approx(HAND_WORKED_BPS)


def test_a_fill_waits_for_its_close_and_a_missing_close_refuses(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]
    assert strats_report(monkeypatch, today=DAYS[2]) == 0  # e3's close is not out yet
    assert len(fills_file(repo).read_text().splitlines()) == 3
    assert gate_3_lines(repo, "a") == []

    tws.executions.append(ib_fill("e4", "SPY", 1, 500.0, MONDAY))
    assert strats_report(monkeypatch, today=date(2026, 12, 1)) == 2  # no Monday close in the data


def test_the_report_refuses_an_account_that_is_not_paper(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    tws.accounts = ["U1234567"]
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]

    assert strats_report(monkeypatch) == 2
    assert not fills_file(repo).exists()


def test_fills_carry_the_commissions_ib_async_kept_and_signed_shares(tws):
    tws.executions = [
        ib_fill("e2", "IEF", -100, 99.9, DAYS[1], 0.999),
        ib_fill("e9", "SPY", 5, 1.0, DAYS[1], None),
    ]

    sold, waiting = ibkr.IBKR().fills(INSTRUMENTS)
    assert (sold["symbol"], sold["shares"], sold["price"], sold["commission"]) == (
        "IEF",
        -100.0,
        99.9,
        0.999,
    )
    assert sold["order_ref"] == "strats-paper-2026-11-25"
    assert waiting["commission"] is None


def test_an_unset_commission_is_no_commission(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS[:2]]
    tws.executions.append(ib_fill(*THREE_FILLS[2][:5], ibkr.UNSET_DOUBLE))
    assert strats_report(monkeypatch) == 2
    assert len(fills_file(repo).read_text().splitlines()) == 2  # e3 waits for a real report


def test_a_fill_outside_instruments_or_in_another_currency_refuses_unsaved(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    euro = ib_fill("eu", "SPY", 1, 500.0, DAYS[0])
    euro.commissionReport.currency = "EUR"
    tws.executions = [ib_fill(*THREE_FILLS[0]), ib_fill("q", "QQQ", 1, 400.0, DAYS[0]), euro]
    assert strats_report(monkeypatch) == 2
    saved = [json.loads(raw)["exec_id"] for raw in fills_file(repo).read_text().splitlines()]
    assert saved == ["e1"]

    euro.execution.orderRef = ibkr.order_ref("other", DAYS[0])  # another portfolio's: no refusal
    tws.executions = [ib_fill(*f) for f in THREE_FILLS] + [euro]
    assert strats_report(monkeypatch) == 0


def test_no_gate_3_line_while_a_fill_waits_for_its_commission(repo, tws, monkeypatch, capsys):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    late = ib_fill("e5", "IEF", 1000, 150.0, DAYS[2], None)  # 50% over the close
    tws.executions = [*(ib_fill(*f) for f in THREE_FILLS), late]
    assert strats_report(monkeypatch) == 2
    assert gate_3_lines(repo, "a") == [] and "rerun for ['e5']" in capsys.readouterr().out


def test_closes_load_through_yesterday_so_a_late_close_is_refetched(repo, tws, monkeypatch):
    paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0)})
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]
    ends = []
    real = data.load

    def spy(symbols, start, end, source="yfinance"):
        ends.append(end)
        return real(symbols, start, end, source)

    strats_report(monkeypatch)  # installs the fake load as data.load
    real = data.load
    monkeypatch.setattr(data, "load", spy)
    at = datetime.combine(MONDAY, time(18), NY)
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=at.astimezone))
    cli.main(["report", "--portfolio", "paper"])
    assert ends == [date(2026, 11, 29)]


def test_a_listed_sleeve_below_gate_2_owns_no_fills(repo, tws, monkeypatch):
    paths = paper(repo, monkeypatch, {"a": (("SPY", "IEF"), 10.0), "b": (("SPY",), 10.0)})
    (repo / "ledger" / "b.jsonl").write_text(
        json.dumps(
            {
                "gate": 1,
                "spec_sha": gates.spec_sha(paths["b"]),
                "frozen_at": "2016-06-01",
                "passed": True,
            }
        )
        + "\n"
    )
    tws.executions = [ib_fill(*f) for f in THREE_FILLS]
    assert strats_report(monkeypatch) == 0  # b never traded, so a's fills are a's
    assert gate_3_lines(repo, "a")[0]["passed"] is True
