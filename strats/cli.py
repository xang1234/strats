"""`strats gate <id> --gate N`, `strats status` and `strats trade --portfolio <name>`.

Gate exit codes: 0 pass, 1 the gate ran and failed, 2 refused and wrote nothing (unknown id,
uncommitted changes, too little data, or gate 2 already ran for this freeze date).
Trade exit codes: 0 traded or nothing to do, 1 error, 2 refused with no order placed, except a
batch that reaches the cutoff or meets another run's orders mid-way, whose message names the
orders it placed.
"""

import argparse
import json
import sys
import tomllib
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from strats import gates
from strats.execution import ibkr, plan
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
    args = parser.parse_args(argv)

    registry = discover()
    if args.command == "trade":
        return _trade(args.portfolio, args.dry_run, registry)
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
        books = []
        for sleeve, strategy in kept:
            universe = strategy.SPEC.universe
            if missing := sorted(set(universe) - set(instruments)):
                raise plan.Refused(f"{sleeve.id} trades {missing}, which instruments.toml lacks")
            prices = data.load(universe, None, None)  # the same call gate 2 makes
            before = strategy.weights(prices.iloc[:-1])  # what yesterday's run saw
            books.append((sleeve.share, universe, strategy.weights(prices), prices.index, before))
        target = plan.target(books)
        month_ago = datetime.now(ibkr.NEW_YORK).date() - timedelta(days=30)
        closes = data.load(tuple(instruments), month_ago, None)
        broker = ibkr.IBKR()
        try:
            now = partial(datetime.now, ibkr.NEW_YORK)  # read again before each order
            ibkr.run(broker, portfolio, target, instruments, closes, now, dry_run)
        finally:
            broker.disconnect()
    except (plan.Refused, data.DataIntegrityError) as refused:
        print(f"strats: refused: {refused}", file=sys.stderr)
        return 2
    return 0


def _toml(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as bad:
        raise plan.Refused(f"cannot read {path}: {bad}") from bad
