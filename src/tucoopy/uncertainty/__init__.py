"""
# Games with values that are not known.

In practice, nobody knows the value of every coalition. This package works with the values that are known and
with what is assumed about the others, and says what can be concluded.
"""

from __future__ import annotations

from .incomplete import (
    IncompleteGame,
    StabilityCheck,
    ValueBounds,
    check_stability,
    has_extension,
    shapley_bounds,
    value_bounds,
)

__all__ = [
    "IncompleteGame",
    "StabilityCheck",
    "ValueBounds",
    "check_stability",
    "has_extension",
    "shapley_bounds",
    "value_bounds",
]
