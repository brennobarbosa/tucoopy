from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import isfinite
from typing import TypeVar

from ..base.exceptions import InvalidParameterError

Number = TypeVar("Number", float, Fraction)


def check_amounts(values: Sequence[Number], *, name: str) -> list[Number]:
    """Nonnegative finite numbers. Integers become `float`; fractions are kept, so the result is exact."""
    if len(values) == 0:
        raise InvalidParameterError(f"{name} must have at least one entry")
    out = [v if isinstance(v, Fraction) else float(v) for v in values]
    if any(not isfinite(v) or v < 0 for v in out):
        raise InvalidParameterError(f"{name} must be finite and nonnegative")
    return out
