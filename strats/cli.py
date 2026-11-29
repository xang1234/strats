"""`strats gate <id> --gate N` and `strats status`.

Exit codes: 0 pass, 1 the gate ran and failed, 2 refused and wrote nothing (unknown id,
uncommitted changes, too little data, or gate 2 already ran for this freeze date).
"""

import argparse
import json
import sys

from strats import gates
from strats.strategies import discover


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strats")
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate", help="run a gate and append its result to the ledger")
    gate.add_argument("id")
    gate.add_argument("--gate", type=int, choices=gates.GATES, required=True)
    commands.add_parser("status", help="print each strategy's highest valid gate")
    args = parser.parse_args(argv)

    registry = discover()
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
