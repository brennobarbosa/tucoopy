"""
# Lexicographic min-max solver (internal).

Shared engine for nucleolus-type solutions (nucleolus, pre-nucleolus, weighted
variants and modiclus). All of them minimize lexicographically a vector of
*affine* excesses ``e_k(x) = const_k - coeffs_k . x`` over the efficiency
hyperplane ``sum(x) = v(N)``, optionally with lower bounds on ``x``.

Each round solves one LP for the largest remaining excess. An excess may be
frozen only if it equals the optimum at **every** optimal solution, not merely at
the one the solver happened to return. A strictly positive dual multiplier
certifies exactly that (complementary slackness), and at least one always exists.
Rows that are linear combinations of frozen rows are constant from then on and
are dropped, so each round raises the rank and at most ``n - 1`` LPs are needed.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from ..base.tolerance import margin
from ..backends.optional_deps import require_module
from ..base.exceptions import BackendError, ConvergenceError

if TYPE_CHECKING:  # pragma: no cover
    from ..diagnostics.linprog_diagnostics import LinprogDiagnostics

L = TypeVar("L", bound=Hashable)

# Rows whose component orthogonal to the frozen rows is below this are dependent.
_RANK_TOL = 1e-9
# Multipliers sum to 1 in every round; anything this small is treated as noise.
_DUAL_TOL = 1e-6


@dataclass(frozen=True)
class AffineExcess(Generic[L]):
    """Excess ``const - sum(coeffs[i] * x[i])`` identified by ``label``."""

    label: L
    const: float
    coeffs: tuple[float, ...]


@dataclass(frozen=True)
class LexMinResult(Generic[L]):
    x: list[float]
    levels: list[float]
    tight: list[list[L]]
    lp_rounds: list[LinprogDiagnostics]


def lexicographic_minimize(
    excesses: Sequence[AffineExcess[L]],
    *,
    n: int,
    total: float,
    lower_bounds: Sequence[float] | None = None,
    tol: float = 1e-9,
    max_rounds: int = 200,
    context: str,
) -> LexMinResult[L]:
    """
    Lexicographically minimize the sorted vector of affine excesses.

    ``excesses`` must span R^n together with the efficiency row; this holds
    whenever every singleton coalition contributes a non-constant excess.
    """
    np = require_module("numpy", extra="lp", context=context)
    from ..backends.lp import linprog_solve
    from ..diagnostics.linprog_diagnostics import linprog_diagnostics

    if n == 1:
        return LexMinResult(x=[float(total)], levels=[], tight=[], lp_rounds=[])

    # Among excesses with identical coefficients only the largest constant can bind.
    groups: dict[tuple[float, ...], list[AffineExcess[L]]] = {}
    for e in excesses:
        groups.setdefault(e.coeffs, []).append(e)
    members = list(groups.values())
    A = np.asarray(list(groups.keys()), dtype=float).reshape(len(members), n)
    a = np.asarray([max(e.const for e in g) for g in members], dtype=float)

    # Frozen (linearly independent) equalities and an orthonormal basis of their span.
    eq_rows: list[Any] = [np.ones(n, dtype=float)]
    eq_rhs: list[float] = [float(total)]
    basis: list[Any] = [np.ones(n, dtype=float) / np.sqrt(float(n))]

    def independent_mask(rows: Any) -> Any:
        Q = np.asarray(basis)
        residual = rows - (rows @ Q.T) @ Q
        residual = residual - (residual @ Q.T) @ Q
        scale = np.maximum(np.linalg.norm(rows, axis=1), 1e-300)
        return np.linalg.norm(residual, axis=1) > _RANK_TOL * scale

    bounds: list[tuple[float | None, float | None]] = [
        (None if lower_bounds is None else float(lower_bounds[i]), None) for i in range(n)
    ]
    bounds.append((None, None))
    cost = np.zeros(n + 1, dtype=float)
    cost[n] = 1.0

    levels: list[float] = []
    tight: list[list[L]] = []
    lp_rounds: list[LinprogDiagnostics] = []
    active = np.flatnonzero(independent_mask(A)) if len(members) else np.zeros(0, dtype=int)

    for _ in range(int(max_rounds)):
        if len(basis) >= n:
            x = np.linalg.solve(np.asarray(eq_rows), np.asarray(eq_rhs))
            return LexMinResult(x=[float(v) for v in x], levels=levels, tight=tight, lp_rounds=lp_rounds)
        if active.size == 0:
            raise ConvergenceError(f"{context}: the excesses do not determine a unique allocation")

        res = linprog_solve(
            cost,
            A_ub=np.hstack([-A[active], -np.ones((active.size, 1), dtype=float)]),
            b_ub=-a[active],
            A_eq=np.hstack([np.asarray(eq_rows), np.zeros((len(eq_rows), 1), dtype=float)]),
            b_eq=np.asarray(eq_rhs, dtype=float),
            bounds=bounds,
            method="highs",
            context=context,
        )
        z = np.asarray(res.x.tolist(), dtype=float)
        t = float(z[n])
        level = 0.0 if abs(t) <= margin(tol, float(np.max(np.abs(a)))) else t

        slack_tol = max(float(tol), 1e-9) * max(1.0, float(np.max(np.abs(a))))
        values = A[active] @ z[:n]
        round_tight = [
            e.label
            for k, xv in zip(active.tolist(), values.tolist())
            for e in members[k]
            if e.const - xv >= t - slack_tol
        ]
        round_tight.sort()  # type: ignore[type-var]

        marginals = getattr(getattr(res, "ineqlin", None), "marginals", None)
        if marginals is None:
            raise BackendError(f"{context}: LP backend did not provide dual values")
        duals = np.abs(np.asarray(list(marginals), dtype=float))
        order = np.argsort(-duals, kind="stable")
        frozen = 0
        for pos in order.tolist():
            if frozen and float(duals[pos]) <= _DUAL_TOL:
                break
            k = int(active[pos])
            if not bool(independent_mask(A[k : k + 1])[0]):
                continue
            q = A[k].copy()
            for _pass in range(2):
                for b in basis:
                    q = q - float(q @ b) * b
            basis.append(q / np.linalg.norm(q))
            eq_rows.append(A[k])
            eq_rhs.append(float(a[k]) - t)
            frozen += 1
            if len(basis) >= n:
                break

        levels.append(level)
        tight.append(round_tight)
        lp_rounds.append(linprog_diagnostics(res))
        active = active[independent_mask(A[active])]

    raise ConvergenceError(f"{context} did not converge: max_rounds exceeded")


__all__ = ["AffineExcess", "LexMinResult", "lexicographic_minimize"]
