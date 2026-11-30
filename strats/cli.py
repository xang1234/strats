"""`strats gate <id> --gate N`, `strats status`, `strats trade --portfolio <name>` and
`strats report --portfolio <name>`.

Gate exit codes: 0 pass, 1 the gate ran and failed, 2 refused and wrote nothing (unknown id,
uncommitted changes, too little data, rows that change once later closes arrive, or gate 2 already
ran for this freeze date).
Trade exit codes: 0 traded or nothing to do, 1 error, 2 refused with no order placed, except a
batch refused mid-way (the cutoff, or pending orders that changed), whose message names the orders
it placed.
Report exit codes: 0 reported, whatever the gate 3 verdicts, 1 error, 2 refused (not a paper
account, a fill still waiting for its commission, outside instruments.toml or paid in another
currency, two traded sleeves sharing a symbol, a missing close, or uncommitted files when a gate 3
line is due). The new fills it read are saved before any refusal after the connection.
"""

import argparse
import json
import sys
import tomllib
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from strats import gates
from strats.execution import ibkr, plan, report
from strats.strategies import discover


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strats")
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate", help="run a gate and append its result to the ledger")
    gate.add_argument("id")
    gate.add_argument("--gate", type=int, choices=gates.GATES, required=True)
    commands.add_parser("status", help="print each strategy's highest valid gate")
    trade = commands.add_parser("trade", help="place today's market-on-close orders on IBKR")
    trade.add_argument("--portfolio", required=True, help="name of a portfolios/<name>.toml file")
    trade.add_argument("--dry-run", action="store_true", help="make every check, place nothing")
    cost = commands.add_parser("report", help="save new fills, compare their cost (gate 3)")
    cost.add_argument("--portfolio", required=True, help="name of a portfolios/<name>.toml file")
    args = parser.parse_args(argv)

    registry = discover()
    if args.command == "trade":
        return _trade(args.portfolio, args.dry_run, registry)
    if args.command == "report":
        return _report(args.portfolio, registry)
    try:
        if args.command == "status":
            for strategy_id, strategy in sorted(registry.items()):
                print(f"{strategy_id}\tgate {gates.highest_valid_gate(strategy)}")
            return 0
        if args.id not in registry:
            known = ", ".join(sorted(registry)) or "none"
            raise gates.GateRefused(f"unknown strategy {args.id!r}; known: {known}")
        line = gates.run_gate(registry[args.id], args.gate)
    except gates.GateRefused as refused:
        print(f"strats: refused: {refused}", file=sys.stderr)
        return 2
    print(json.dumps(line, indent=2))
    return 0 if line["passed"] else 1


def _trade(portfolio: str, dry_run: bool, registry: dict) -> int:
    from strats import data  # deferred like gates: only trade and gate need the data vendor

    try:
        sleeves = plan.sleeves(_toml(Path("portfolios") / f"{portfolio}.toml"))
        instruments = plan.instruments(_toml(Path("instruments.toml")))
        kept, skipped = plan.eligible(sleeves, registry, gates.validated)
        for sleeve_id, why in skipped.items():
            print(f"{sleeve_id}: not traded: {why}")
        today = datetime.now(ibkr.NEW_YORK).date()
        yesterday = today - timedelta(days=1)  # data.load reads its own clock without an end
        books = []
        for sleeve, strategy in kept:
            universe = strategy.SPEC.universe
            if missing := sorted(set(universe) - set(instruments)):
                raise plan.Refused(f"{sleeve.id} trades {missing}, which instruments.toml lacks")
            prices = data.load(universe, None, yesterday)  # the closes gate 2 loads
            if len(prices) < 2:  # yesterday's run needs a close before the last
                raise plan.Refused(f"{sleeve.id} has {len(prices)} close; it needs 2")
            weights = gates.rows_known(strategy, prices, today)
            # yesterday's run
            before = gates.rows_known(strategy, prices.iloc[:-1], prices.index[-1])
            books.append((sleeve.share, universe, weights, prices.index, before))
        benched = [registry[s].SPEC.universe for s in skipped if s in registry]
        target = plan.target(books, benched)
        closes = data.load(tuple(instruments), today - timedelta(days=30), yesterday)
        broker = ibkr.IBKR()
        try:
            now = partial(datetime.now, ibkr.NEW_YORK)  # read again before each order
            ibkr.run(broker, portfolio, target, instruments, closes, today, now, dry_run)
        finally:
            broker.disconnect()
    except (plan.Refused, gates.GateRefused, data.DataIntegrityError) as refused:
        print(f"strats: refused: {refused}", file=sys.stderr)
        return 2
    return 0


def _report(portfolio: str, registry: dict) -> int:
    from strats import data

    try:
        sleeves = plan.sleeves(_toml(Path("portfolios") / f"{portfolio}.toml"))
        instruments = plan.instruments(_toml(Path("instruments.toml")))
        today = datetime.now(ibkr.NEW_YORK).date()
        broker = ibkr.IBKR()
        try:
            ibkr.require_paper(broker)
            fetched = broker.fills(instruments)
        finally:
            broker.disconnect()
        report.run(portfolio, fetched, sleeves, registry, today, data.load, set(instruments))
    except (plan.Refused, gates.GateRefused, data.DataIntegrityError) as refused:
        print(f"strats: refused: {refused}", file=sys.stderr)
        return 2
    return 0


def _toml(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as bad:
        raise plan.Refused(f"cannot read {path}: {bad}") from bad
