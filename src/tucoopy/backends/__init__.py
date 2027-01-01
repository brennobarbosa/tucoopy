"""
Optional-dependency backends and runtime adapters.

This package contains runtime adapters for optional dependencies (LP backends,
NumPy fast paths, etc.). Type-level contracts live in `tucoopy.base.types`.

Notes
-----
- The canonical LP entrypoint for the rest of the package is
  `tucoopy.backends.lp.linprog_solve`.
- This subpackage is mostly an internal boundary: higher-level modules should
  depend on adapter functions, not on the API of the solver.
"""

from __future__ import annotations
from .lp import ConstraintInfo, LinprogFailure, LinprogResult, linprog_solve

__all__ = ["ConstraintInfo", "LinprogFailure", "LinprogResult", "linprog_solve"]

