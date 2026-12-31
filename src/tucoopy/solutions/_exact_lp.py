"""
# Exact min-max solver (internal).

Finds the smallest `t` for which some `x` satisfies

    x(S) + w_S t >= c_S   for every open coalition S,
    x(T) = b_T            for every settled coalition T,
    x_i >= l_i            for every player with a lower bound,

using only rational numbers, so there is no tolerance and no rounding error.

The method is the revised simplex applied to the dual, which has only `n + 1` rows. An
open coalition and its complement always give a starting point, because together they
form the grand coalition. After a degenerate step Bland's rule is used, so the method
always terminates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

ZERO = Fraction(0)
ONE = Fraction(1)


@dataclass(frozen=True)
class MinMax:
    t: Fraction
    x: list[Fraction]
    # Open coalitions and bounds with positive multipliers: they hold with equality in every solution.
    coalitions: list[int]
    bounds: list[int]


def _indicator(mask: int, n: int) -> list[Fraction]:
    return [ONE if mask >> i & 1 else ZERO for i in range(n)]


def subset_sums(x: Sequence[Fraction]) -> tuple[list[int], int]:
    """`x(S)` for every mask, as integers over a common denominator."""
    den = lcm(*(xi.denominator for xi in x))
    sums = [0]
    for xi in x:
        step = xi.numerator * (den // xi.denominator)
        sums += [s + step for s in sums]
    return sums, den


def _invert(columns: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(columns)
    a = [[columns[j][i] for j in range(m)] + [ONE if k == i else ZERO for k in range(m)] for i in range(m)]
    for c in range(m):
        p = next(r for r in range(c, m) if a[r][c])
        a[c], a[p] = a[p], a[c]
        inv = 1 / a[c][c]
        a[c] = [v * inv for v in a[c]]
        for r in range(m):
            f = a[r][c]
            if r != c and f:
                a[r] = [v - f * u if u else v for v, u in zip(a[r], a[c])]
    return [row[m:] for row in a]


class Span:
    """Span of the vectors of some coalitions, starting with the grand coalition."""

    def __init__(self, n: int) -> None:
        self.n = n
        self._rows: list[tuple[int, list[Fraction]]] = []  # reduced rows, with the position of their 1
        self.add((1 << n) - 1)

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, mask: int) -> bool:
        """Add a coalition. Returns False if it was already in the span."""
        q = _indicator(mask, self.n)
        for lead, row in self._rows:
            f = q[lead]
            if f:
                q = [a - f * b for a, b in zip(q, row)]
        new = next((i for i, a in enumerate(q) if a), None)
        if new is None:
            return False
        q = [a / q[new] for a in q]
        self._rows = [(p, [a - r[new] * b for a, b in zip(r, q)]) for p, r in self._rows] + [(new, q)]
        return True

    def outside(self, masks: Sequence[int]) -> list[int]:
        """The coalitions that are not in the span."""
        leads = {p for p, _ in self._rows}
        found = [False] * (1 << self.n)
        # Vectors orthogonal to the span, one for each free position.
        for free in (i for i in range(self.n) if i not in leads):
            y = [ZERO] * self.n
            y[free] = ONE
            for p, row in self._rows:
                y[p] = -row[free]
            sums, _ = subset_sums(y)
            found = [f or s != 0 for f, s in zip(found, sums)]
        return [S for S in masks if found[S]]


def minimize_largest(
    n: int,
    *,
    open_values: dict[int, Fraction],
    weights: dict[int, int] | None = None,
    settled: dict[int, Fraction],
    lower: dict[int, Fraction],
) -> MinMax | None:
    """
    Solve the problem described at the top of the module.

    `settled` must have independent coalitions, including the grand coalition, and `open_values`
    every other coalition outside their span. Returns None if no `x` satisfies the conditions.
    """
    m = n + 1
    N = (1 << n) - 1
    first_bound = 1 << n
    first_settled = first_bound + n
    settled_masks = list(settled)

    def weight(S: int) -> Fraction:
        return Fraction(weights[S]) if weights is not None else ONE

    def column(j: int) -> list[Fraction]:
        if j < first_bound:
            return _indicator(j, n) + [weight(j)]
        if j < first_settled:
            return _indicator(1 << (j - first_bound), n) + [ZERO]
        return _indicator(settled_masks[j - first_settled], n) + [ZERO]

    def cost(j: int) -> Fraction:
        if j < first_bound:
            return open_values[j]
        if j < first_settled:
            return lower[j - first_bound]
        return settled[settled_masks[j - first_settled]]

    # Starting basis: the settled coalitions, a pair of complements, and open players.
    start = next(iter(open_values))
    basis = [first_settled + k for k in range(len(settled_masks))] + [start, N ^ start]
    span = Span(n)
    for T in settled_masks:
        span.add(T)
    span.add(start)
    for i in range(n):
        if len(basis) < m and 1 << i in open_values and span.add(1 << i):
            basis.append(1 << i)
    inverse = _invert([column(j) for j in basis])

    scale = lcm(*(v.denominator for v in open_values.values()))
    masks = list(open_values)
    integer_values = [v.numerator * (scale // v.denominator) for v in open_values.values()]
    integer_weights = [1 if weights is None else weights[S] for S in masks]

    careful = False
    while True:
        costs = [cost(j) for j in basis]
        y = [sum((c * row[k] for c, row in zip(costs, inverse) if c and row[k]), ZERO) for k in range(m)]
        x, t = y[:n], y[n]

        # Violation of each open coalition, times the positive number `scale * den`.
        den = lcm(t.denominator, *(xi.denominator for xi in x))
        sums = [0]
        for xi in x:
            step = xi.numerator * (den // xi.denominator) * scale
            sums += [s + step for s in sums]
        level = t.numerator * (den // t.denominator) * scale
        gaps = [den * v - sums[S] - w * level for S, v, w in zip(masks, integer_values, integer_weights)]
        candidates = [(g, S) for g, S in zip(gaps, masks) if g > 0]
        for i, bound in lower.items():
            if bound > x[i]:
                candidates.append((int((bound - x[i]) * scale * den) + 1, first_bound + i))
        rhs = [row[n] for row in inverse]
        if not candidates:
            return MinMax(
                t=t,
                x=x,
                coalitions=[j for j, v in zip(basis, rhs) if v > 0 and j < first_bound],
                bounds=[j - first_bound for j, v in zip(basis, rhs) if v > 0 and first_bound <= j < first_settled],
            )
        entering = min(j for _, j in candidates) if careful else max(candidates)[1]

        a = column(entering)
        d = [sum((u * v for u, v in zip(row, a) if u and v), ZERO) for row in inverse]
        ratios = [(rhs[r] / d[r], basis[r], r) for r in range(m) if d[r] > 0 and basis[r] < first_settled]
        if not ratios:
            return None
        step_size, _, leaving = min(ratios)
        careful = step_size == 0
        pivot_row = [v / d[leaving] for v in inverse[leaving]]
        inverse = [
            pivot_row if r == leaving else ([v - d[r] * u for v, u in zip(row, pivot_row)] if d[r] else row)
            for r, row in enumerate(inverse)
        ]
        basis[leaving] = entering


__all__ = ["MinMax", "Span", "minimize_largest", "subset_sums"]
