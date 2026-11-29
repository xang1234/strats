"""A strategy's pre-registered rules: what it trades, what it claims, and what its gates require."""

import math
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType

from strats.backtest import METRICS

_SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_BOUNDS = {"min": operator.ge, "max": operator.le}


def _oos_rule(key: str):
    """'sharpe_min' -> ('sharpe', operator.ge): the metric and how it compares to the threshold."""
    metric, _, bound = key.rpartition("_")
    if metric not in METRICS or bound not in _BOUNDS:
        raise ValueError(f"oos_pass key {key!r} must be <metric>_min or <metric>_max, {METRICS}")
    return metric, _BOUNDS[bound]


def _is_number(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _is_date(x) -> bool:
    return isinstance(x, date) and not isinstance(x, datetime)


@dataclass(frozen=True)
class Spec:
    id: str  # lowercase slug; names the ledger file
    source: str  # "concretum" | "ssrn" | "alpha-architect" | "own" | ...
    url: str | None
    published: date | None  # None for own research: the freeze date then comes from git
    in_sample: tuple[date, date]  # the data the rules were designed on; sets the freeze date
    universe: tuple[str, ...]  # symbols in the data layer's namespace
    rebalance: str  # "M" | "W" | "D"
    signal_lag: int  # bars between signal and fill in gate 2 and live
    claims: Mapping[str, float]  # gate 1 targets, e.g. {"sharpe": 0.68, "max_dd": -0.117}
    tolerance: Mapping[str, float]  # gate 1 absolute tolerance, one per claim
    oos_pass: Mapping[str, float]  # gate 2 thresholds, e.g. {"sharpe_min": 0.3, "years_min": 3}
    cost_bps: float  # per-side cost assumed in backtests
    # Where the claims were measured, when that is not in_sample: a later update of a paper, or a
    # stretch our data covers. Gate 1 checks claims here; the freeze date still ignores it.
    claims_window: tuple[date, date] | None = None

    def __post_init__(self) -> None:
        def require(ok, problem: str) -> None:
            if not ok:
                raise ValueError(f"spec {self.id!r}: {problem}")

        require(isinstance(self.id, str) and _SLUG.fullmatch(self.id), "id must be a slug")
        require(isinstance(self.source, str) and self.source, "source must be non-empty")
        require(
            self.published is None or _is_date(self.published),
            "published must be a date (not a datetime) or None",
        )
        require(
            self.published is None or self.published <= date.today(),
            "published must not be in the future",
        )
        require(
            isinstance(self.in_sample, tuple)
            and len(self.in_sample) == 2
            and all(_is_date(d) for d in self.in_sample)
            and self.in_sample[0] < self.in_sample[1],
            "in_sample must be (start, end) dates with start < end",
        )
        require(
            self.claims_window is None
            or (
                isinstance(self.claims_window, tuple)
                and len(self.claims_window) == 2
                and all(_is_date(d) for d in self.claims_window)
                and self.claims_window[0] < self.claims_window[1]
            ),
            "claims_window must be None or (start, end) dates with start < end",
        )
        require(
            isinstance(self.universe, tuple)
            and self.universe
            and all(isinstance(s, str) and s for s in self.universe)
            and len(set(self.universe)) == len(self.universe),
            "universe must be a non-empty tuple of distinct symbols",
        )
        require(self.rebalance in ("M", "W", "D"), "rebalance must be 'M', 'W' or 'D'")
        require(
            isinstance(self.signal_lag, int)
            and not isinstance(self.signal_lag, bool)
            and self.signal_lag >= 0,
            "signal_lag must be an int >= 0",
        )
        require(
            isinstance(self.claims, Mapping) and self.claims and set(self.claims) <= set(METRICS),
            f"claims must be a non-empty dict keyed by {METRICS}",
        )
        require(
            isinstance(self.tolerance, Mapping) and self.tolerance.keys() == self.claims.keys(),
            "tolerance needs exactly one entry per claim",
        )
        require(all(_is_number(v) for v in self.claims.values()), "claims must be finite numbers")
        require(
            all(_is_number(v) and v >= 0 for v in self.tolerance.values()),
            "tolerances must be finite numbers >= 0",
        )
        require(
            isinstance(self.oos_pass, Mapping) and self.oos_pass,
            "oos_pass must be a non-empty dict, or gate 2 passes anything",
        )
        for key in self.oos_pass:
            _oos_rule(key)
        require(
            _is_number(self.oos_pass.get("years_min")) and self.oos_pass["years_min"] > 0,
            "oos_pass needs years_min > 0, or gate 2 can pass on a few weeks of data",
        )
        require(
            all(_is_number(v) for v in self.oos_pass.values()),
            "oos_pass thresholds must be finite numbers",
        )
        require(_is_number(self.cost_bps) and self.cost_bps >= 0, "cost_bps must be >= 0")
        # Copies behind read-only views, so neither weights() nor the caller's dict can edit them.
        for name in ("claims", "tolerance", "oos_pass"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def gate_1_window(self) -> tuple[date, date]:
        """The window gate 1 checks the claims on."""
        return self.claims_window or self.in_sample

    def reproduces_claims(self, metrics: dict[str, float]) -> bool:
        """Gate 1: every claimed metric within its tolerance."""
        return all(abs(metrics[k] - c) <= self.tolerance[k] for k, c in self.claims.items())

    def passes_oos(self, metrics: dict[str, float]) -> bool:
        """Gate 2: every oos_pass threshold met."""
        for key, threshold in self.oos_pass.items():
            metric, meets = _oos_rule(key)
            if not meets(metrics[metric], threshold):
                return False
        return True
