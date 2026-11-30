"""Gate 3: what a portfolio's fills cost, against each sleeve's assumed cost_bps.

`strats report --portfolio <name>` appends the portfolio's new fills to ledger/fills/<name>.jsonl,
prices each one against its session's official close, and gives it to the one sleeve whose universe
holds its symbol. A sleeve at gate 2 with MIN_DAYS rebalance days of fills gets a gate 3 line, which
passes when its notional-weighted cost is at most its spec's cost_bps.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import pandas as pd

from strats import gates
from strats.execution.plan import MIN_GATE, Refused, Sleeve

# ponytail: one N for every sleeve, and a guess. Per spec: add `gate_3_days: int = MIN_DAYS` to
# Spec. A defaulted field changes no strategy file's bytes, so no spec_sha moves.
MIN_DAYS = 3


def run(
    portfolio: str,
    fetched: Iterable[dict],
    sleeves: Iterable[Sleeve],
    registry: Mapping[str, ModuleType],
    today: date,
    load: Callable[..., pd.DataFrame],
    known: Collection[str],
) -> None:
    """Save the portfolio's new fills from fetched (IBKR.fills), print each sleeve's realised cost,
    and record gate 3 for the sleeves that have the days. load is strats.data.load, and today the
    New York date, whose close data.load does not have yet. known holds instruments.toml's symbols.

    Saves a fill only once it is complete and priceable: a USD commission and a known symbol. No
    gate 3 line is recorded while one of the portfolio's fills waits for its commission, so a late
    expensive fill cannot be left out of a pass, and the run then raises Refused. Raises Refused,
    after the fills are saved, also for a
    fill in a symbol outside known or with a commission in another currency, when two sleeves trade
    one symbol, since its fills then belong to no one sleeve, or when a fill's session has no close.
    Raises GateRefused while files are uncommitted and a gate 3 line is due.
    """
    ref = re.compile(rf"strats-{re.escape(portfolio)}-\d{{4}}-\d{{2}}-\d{{2}}")
    ours = [f for f in fetched if ref.fullmatch(f["order_ref"])]
    path = Path("ledger") / "fills" / f"{portfolio}.jsonl"
    complete = [f for f in ours if f["commission"] is not None]
    fills, new = save(
        path, [f for f in complete if f["commission_currency"] == "USD" and f["symbol"] in known]
    )
    print(f"{path}: {new} new fills, {len(fills)} saved")
    saved = {f["exec_id"] for f in fills}
    if bad := sorted(f["exec_id"] for f in complete if f["exec_id"] not in saved):
        raise Refused(
            f"fills {bad} are in a symbol outside instruments.toml or paid commission in another "
            "currency; fix instruments.toml or check them in TWS, then rerun"
        )
    if waiting := sorted(f["exec_id"] for f in ours if f["exec_id"] not in saved):
        print(f"no commission report yet, so not saved and no gate 3 line; rerun for {waiting}")

    books: dict[str, tuple[int, ModuleType]] = {}
    for sleeve in sleeves:
        if (strategy := registry.get(sleeve.id)) is None:
            print(f"{sleeve.id}: no strategy has this id")
            continue
        gate, strategy = gates.validated(strategy)
        if strategy.SPEC.id != sleeve.id:
            raise Refused(f"sleeve {sleeve.id!r} reads a file that is now {strategy.SPEC.id!r}")
        books[sleeve.id] = gate, strategy
    # Only sleeves strats trade own fills: a listed sleeve below MIN_GATE never placed an order.
    owner = owners({s: st.SPEC.universe for s, (g, st) in books.items() if g >= MIN_GATE})
    if stray := Counter(f["symbol"] for f in fills if f["symbol"] not in owner):
        print(f"fills in symbols no sleeve trades, left out: {dict(stray)}")

    def session(fill: Mapping) -> date:
        return date.fromisoformat(fill["order_ref"][-10:])

    priced = [f for f in fills if f["symbol"] in owner and session(f) < today]
    if later := sum(f["symbol"] in owner for f in fills) - len(priced):
        print(f"{later} fills wait for their session's close")
    closes = pd.DataFrame()
    if priced:
        days = [session(f) for f in priced]
        symbols = sorted({f["symbol"] for f in priced})
        # Ends yesterday, not at the last fill: data.load caches a range as covered once asked,
        # so a close Yahoo had not published yet is refetched on a later day.
        closes = load(symbols, min(days), today - timedelta(days=1), source="yfinance-close")
    costs: dict[str, list[tuple[date, float, float]]] = {s: [] for s in books}
    for f in priced:
        try:
            close = closes.at[pd.Timestamp(session(f)), f["symbol"]]
        except KeyError:
            close = math.nan
        if not close > 0:
            raise Refused(f"no close for {f['symbol']} on {session(f)} to price {f['exec_id']}")
        notional = abs(f["shares"]) * f["price"]
        costs[owner[f["symbol"]]].append((session(f), notional, cost_bps(f, close)))

    print(
        f"{'sleeve':<26}{'gate':>5}{'days':>6}{'fills':>7}{'notional':>14}{'bps':>8}{'assumed':>9}"
    )
    due = []
    for sleeve_id, (gate, strategy) in books.items():
        m, assumed = summary(costs[sleeve_id]), strategy.SPEC.cost_bps
        print(
            f"{sleeve_id:<26}{gate:>5}{m['days']:>6}{m['fills']:>7}{m['notional']:>14,.0f}"
            f"{m['realised_bps']:>8.2f}{assumed:>9.2f}"
        )
        if gate < 2:
            print("  gate 3 needs gate 2 first")
        elif m["days"] < MIN_DAYS:
            print(f"  gate 3 needs {MIN_DAYS} rebalance days of fills")
        else:
            due.append((sleeve_id, strategy, m, m["realised_bps"] <= assumed))
    for sleeve_id, strategy, m, passed in [] if waiting else due:
        line = gates.record_gate_3(strategy, m, passed)
        verdict = "passed" if passed else "failed"
        print(f"{sleeve_id}: gate 3 {verdict}, {'recorded' if line else 'as already recorded'}")
    if waiting:  # a scheduled run must not pass quietly over a fill TWS may soon forget
        raise Refused(f"fills {waiting} have no commission report yet; rerun before midnight")


def save(path: Path, fills: Iterable[dict]) -> tuple[list[dict], int]:
    """Append the fills whose exec_id path lacks. Returns every saved fill and the count of new ones.
    TWS serves only recent executions, so the file is the record: its lines are never rewritten.
    """
    # ponytail: an execution IBKR corrects comes back under a new execId and is saved beside the
    # one it corrects. Drop superseded execIds here if a correction ever shows up.
    saved = []
    if path.exists():
        saved = [json.loads(raw) for raw in path.read_text().splitlines() if raw.strip()]
    seen = {f["exec_id"] for f in saved}
    new = sorted(
        (f for f in fills if f["exec_id"] not in seen), key=lambda f: (f["time"], f["exec_id"])
    )
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as out:
            out.write("".join(json.dumps(f, allow_nan=False) + "\n" for f in new))
    return saved + new, len(new)


def owners(universes: Mapping[str, Iterable[str]]) -> dict[str, str]:
    """Each symbol's sleeve, from sleeve id -> universe. Refused when two sleeves trade a symbol."""
    owner: dict[str, str] = {}
    for sleeve_id, symbols in universes.items():
        for s in symbols:
            if s in owner:
                raise Refused(
                    f"{owner[s]} and {sleeve_id} both trade {s}, so its fills have no sleeve"
                )
            owner[s] = sleeve_id
    return owner


def cost_bps(fill: Mapping, close: float) -> float:
    """A fill's cost in bps of its notional: its distance from the close, positive when a buy paid
    more or a sell got less, plus its commission."""
    side = math.copysign(1.0, fill["shares"])
    notional = abs(fill["shares"]) * fill["price"]
    return 1e4 * (side * (fill["price"] - close) / close + fill["commission"] / notional)


def summary(costs: list[tuple[date, float, float]]) -> dict:
    """Gate 3 metrics from (session, notional, bps) per fill."""
    notional = math.fsum(n for _, n, _ in costs)
    weighted = math.fsum(n * bps for _, n, bps in costs)
    return {
        "days": len({day for day, _, _ in costs}),
        "fills": len(costs),
        "notional": notional,
        "realised_bps": weighted / notional if notional else math.nan,
    }
