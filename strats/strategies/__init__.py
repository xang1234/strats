"""The strategy registry is this package: every module in it is one strategy.

A strategy module exports SPEC (a strats.spec.Spec) and weights(prices) -> DataFrame.
See ADDING_A_PAPER.md.
"""

import importlib
import pkgutil
from types import ModuleType

from strats.spec import Spec


def discover(package: str = __name__) -> dict[str, ModuleType]:
    """Import every module in the package and return them keyed by SPEC.id."""
    found: dict[str, ModuleType] = {}
    for info in pkgutil.iter_modules(importlib.import_module(package).__path__):
        module = importlib.import_module(f"{package}.{info.name}")
        spec = getattr(module, "SPEC", None)
        if not isinstance(spec, Spec) or not callable(getattr(module, "weights", None)):
            raise TypeError(f"{module.__name__} must export SPEC (a Spec) and weights(prices)")
        if spec.id in found:
            raise ValueError(
                f"{module.__name__} and {found[spec.id].__name__} share id {spec.id!r}"
            )
        found[spec.id] = module
    return found
