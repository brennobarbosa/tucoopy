"""Linear program whose variables are the unknown values of an incomplete game."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from math import inf
from typing import Any

from ..backends.lp import linprog_solve
from ..backends.optional_deps import require_module
from ..base.coalition import all_coalitions, subcoalitions
from ..base.exceptions import BackendError

#: `{S: a}` stands for the inequality "sum of a * v(S) <= 0".
Inequality = dict[int, float]


def _monotonic(n: int) -> Iterator[Inequality]:
    for S in all_coalitions(n):
        yield from ({S: 1.0, S | 1 << i: -1.0} for i in range(n) if not S >> i & 1)


def _superadditive(n: int) -> Iterator[Inequality]:
    for union in all_coalitions(n):
        for S in subcoalitions(union):
            T = union & ~S
            if 0 < S < T:
                yield {S: 1.0, T: 1.0, union: -1.0}


def _convex(n: int) -> Iterator[Inequality]:
    # It is enough to compare what player i adds before and after one other player arrives.
    for S in all_coalitions(n):
        outside = [1 << i for i in range(n) if not S >> i & 1]
        for k, i in enumerate(outside):
            for j in outside[:k]:
                yield {S | i: 1.0, S | j: 1.0, S | i | j: -1.0, S: -1.0}


_RULES = {"monotonic": _monotonic, "superadditive": _superadditive, "convex": _convex}


class ExtensionProgram:
    """
    All extensions of an incomplete game, described by linear inequalities.

    Parameters
    ----------
    n_players
        Number of players.
    known
        Known values, by bitmask.
    assume
        Names of the assumptions.
    eps
        How much an inequality may be broken, because of rounding.
    """

    def __init__(
        self,
        n_players: int,
        known: Mapping[int, float],
        assume: Collection[str],
        eps: float,
    ) -> None:
        np = require_module("numpy", extra="lp", context="incomplete games")
        self._known = known
        self._column = {S: k for k, S in enumerate(S for S in all_coalitions(n_players) if S not in known)}
        self._eps = eps
        self._known_values_agree = True

        rows: list[tuple[list[int], list[float]]] = []
        self._b: list[float] = []
        for name in assume:
            for inequality in _RULES[name](n_players):
                constant, coefficients = self._split(inequality)
                if coefficients:
                    rows.append((list(coefficients), list(coefficients.values())))
                    self._b.append(-constant)
                elif constant > eps:
                    self._known_values_agree = False
        self._np = np
        self._A: Any = np.zeros((len(rows), len(self._column)))
        for r, (columns, values) in enumerate(rows):
            self._A[r, columns] = values

    def _split(self, weights: Mapping[int, float]) -> tuple[float, dict[int, float]]:
        """Separate a weighted sum into the part already known and the coefficients of the unknown values."""
        constant = sum(a * self._known[S] for S, a in weights.items() if S in self._known)
        return constant, {self._column[S]: a for S, a in weights.items() if S in self._column}

    def is_feasible(self, at_most: Mapping[int, float] | None = None) -> bool:
        """
        Whether there is an extension, and one that respects the upper limits `at_most` for the unknown values.

        Asking the solver for any solution is not reliable when only a few exist: HiGHS may say that there is none
        because of rounding. Instead, find how much the inequalities must be broken. This program always has an optimum.
        """
        if not self._known_values_agree or not self._column:
            return self._known_values_agree
        np = self._np
        limits = {self._column[S]: limit for S, limit in (at_most or {}).items()}
        limit_rows = np.eye(len(self._column))[list(limits)]
        A = np.vstack([self._A, limit_rows])
        violation = np.full((len(A), 1), -1.0)
        res = linprog_solve(
            [0.0] * len(self._column) + [1.0],
            A_ub=np.hstack([A, violation]),
            b_ub=[*self._b, *limits.values()],
            bounds=[(None, None)] * len(self._column) + [(0.0, None)],
            context="incomplete games",
        )
        return res.fun is not None and res.fun <= self._eps

    def limits(self, weights: Mapping[int, float]) -> tuple[float, float]:
        """
        Smallest and largest weighted sum of the values among all extensions, which must exist.

        The limits are infinite if the sum can be as small or as large as one wants.
        """
        constant, coefficients = self._split(weights)
        if not coefficients:
            return constant, constant
        lowest = self._lowest(coefficients)
        highest = -self._lowest({k: -a for k, a in coefficients.items()})
        return constant + lowest, constant + highest

    def _lowest(self, coefficients: Mapping[int, float]) -> float:
        c = [0.0] * len(self._column)
        for k, a in coefficients.items():
            c[k] = a

        res = self._minimize(c, self._b, bound=None)
        if res.success:
            return float(res.fun)
        # Solvers often confuse "no limit" with "no solution". There is no limit if the values can move in some
        # direction that breaks no inequality, however far they go, and that always reduces the sum.
        direction = self._minimize(c, [0.0] * len(self._b), bound=1.0)
        if direction.success and direction.fun < -1e-6:
            return -inf
        raise BackendError(f"incomplete games: {res.message}")

    def _minimize(self, c: list[float], b: list[float], *, bound: float | None) -> Any:
        """Minimize a weighted sum of the unknown values, each one between `-bound` and `bound`."""
        return linprog_solve(
            c,
            A_ub=self._A if b else None,
            b_ub=b or None,
            bounds=[(None if bound is None else -bound, bound)] * len(c),
            require_success=False,
            context="incomplete games",
        )


__all__ = ["ExtensionProgram"]
