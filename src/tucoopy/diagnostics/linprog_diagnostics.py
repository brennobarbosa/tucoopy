"""
# Linear-programming (LP) diagnostics and explanations.

This module contains small, serialization-friendly helpers to extract a stable
subset of information from LP solver results, plus higher-level helpers used by
tucoopy to expose LP-based explanations in analysis outputs.

Notes
-----
Linear programming is optional in tucoopy. If no solver is installed, higher-level helpers raise an
`ImportError` that says what to install (``pip install "tucoopy[lp]"``).

Examples
--------
>>> from tucoopy.diagnostics.linprog_diagnostics import LinprogDiagnostics, explain_linprog
>>> d = LinprogDiagnostics(0, "Optimal", 1.0, [1.0, 2.0], [0.0], [0.0], [0.0])
>>> explain_linprog(d)
['status=0', 'fun=1', 'Optimal']
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..backends.lp import LinprogResult
from ..base.types import GameProtocol


@dataclass(frozen=True)
class LinprogDiagnostics:
    """
    Diagnostics of a linear program solved by HiGHS.

    Parameters
    ----------
    status : int, optional
        Solver status code.
    message : str, optional
        Solver message.
    fun : float, optional
        Objective function value.
    x : list of float, optional
        Solution vector.
    ineqlin_residual : list of float, optional
        Inequality constraint residuals.
    ineqlin_marginals : list of float, optional
        Inequality constraint multipliers.
    eqlin_marginals : list of float, optional
        Equality constraint multipliers.

    Methods
    -------
    to_dict()
        Returns diagnostics as a dictionary.

    Examples
    --------
    >>> d = LinprogDiagnostics(0, "Optimal", 1.0, [1.0, 2.0], [0.0], [0.0], [0.0])
    >>> d.to_dict()["message"]
    'Optimal'
    """
    status: int | None
    message: str | None
    fun: float | None
    x: list[float] | None
    ineqlin_residual: list[float] | None
    ineqlin_marginals: list[float] | None
    eqlin_marginals: list[float] | None

    def to_dict(self) -> dict[str, object]:
        """
        Returns diagnostics as a dictionary.

        Returns
        -------
        dict
            Dictionary representation of diagnostics.

        Examples
        --------
        >>> d = LinprogDiagnostics(0, "Optimal", 1.0, [1.0, 2.0], [0.0], [0.0], [0.0])
        >>> d.to_dict()["x"]
        [1.0, 2.0]
        """
        return asdict(self)


def linprog_diagnostics(res: LinprogResult) -> LinprogDiagnostics:
    """
    Extracts what is worth showing or saving from the result of a linear program.

    Parameters
    ----------
    res : LinprogResult
        Result of `tucoopy.backends.lp.linprog_solve`.

    Returns
    -------
    LinprogDiagnostics
        Diagnostics extracted from the result.

    Examples
    --------
    >>> from tucoopy.backends.lp import linprog_solve
    >>> res = linprog_solve([-1, -2], A_ub=[[1, 1]], b_ub=[2])
    >>> diag = linprog_diagnostics(res)
    >>> diag.status
    0
    """
    def numbers(values: Any) -> list[float] | None:
        return None if values is None else [float(v) for v in values]

    return LinprogDiagnostics(
        status=res.status,
        message=res.message,
        fun=res.fun,
        x=numbers(res.x),
        ineqlin_residual=numbers(res.ineqlin and res.ineqlin.residual),
        ineqlin_marginals=numbers(res.ineqlin and res.ineqlin.marginals),
        eqlin_marginals=numbers(res.eqlin and res.eqlin.marginals),
    )


def explain_linprog(diag: LinprogDiagnostics) -> list[str]:
    """
    Generates a readable summary for UI/debug of LP diagnostics.

    Parameters
    ----------
    diag : LinprogDiagnostics
        Diagnostics extracted from the solver.

    Returns
    -------
    list of str
        Lines of textual summary.

    Examples
    --------
    >>> diag = LinprogDiagnostics(0, "Optimal", 1.0, [1.0, 2.0], [0.0], [0.0], [0.0])
    >>> explain_linprog(diag)
    ['status=0', 'fun=1', 'Optimal']
    """
    lines: list[str] = []
    if diag.status is not None:
        lines.append(f"status={int(diag.status)}")
    if diag.fun is not None:
        lines.append(f"fun={float(diag.fun):.6g}")
    if diag.message:
        lines.append(str(diag.message))
    return lines


def _truncate_list(values: list[Any], max_len: int | None) -> tuple[list[Any], dict[str, Any]]:
    """
    Truncate a list to a maximum number of elements, returning metadata.

    Parameters
    ----------
    values : list
        List of elements.
    max_len : int, optional
        Maximum number of elements to return.

    Returns
    -------
    tuple
        (truncated list, metadata)

    Examples
    --------
    >>> _truncate_list([1, 2, 3], 2)
    ([1, 2], {'count_total': 3, 'count_returned': 2, 'truncated': True})
    """
    if max_len is None:
        return values, {"count_total": len(values), "count_returned": len(values), "truncated": False}
    m = max(0, int(max_len))
    if len(values) <= m:
        return values, {"count_total": len(values), "count_returned": len(values), "truncated": False}
    return values[:m], {"count_total": len(values), "count_returned": m, "truncated": True}


def build_lp_explanations(game: GameProtocol, *, tol: float = 1e-9, max_list: int = 256) -> dict[str, Any]:
    """
    Compute LP-based explanations for cooperative game analysis.

    Parameters
    ----------
    game : Game
        Cooperative game instance.
    tol : float, optional
        Numerical tolerance (default 1e-9).
    max_list : int, optional
        Maximum number of elements in returned lists.

    Returns
    -------
    dict
        Dictionary with balancedness and least core explanations.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.diagnostics.linprog_diagnostics import build_lp_explanations
    >>> sorted(build_lp_explanations(g))
    ['balancedness_check', 'least_core']
    """
    from ..properties.balancedness import balancedness_check
    from ..geometry.least_core_set import least_core

    out: dict[str, Any] = {}
    bal = balancedness_check(game, tol=tol)
    weights_list = [{"coalition_mask": int(S), "weight": float(w)} for S, w in bal.weights.items()]
    weights_list.sort(key=lambda r: (-r["weight"], r["coalition_mask"]))
    weights_list, weights_meta = _truncate_list(weights_list, max_list)
    out["balancedness_check"] = {
        "core_nonempty": bool(bal.core_nonempty),
        "objective": float(bal.objective),
        "weights": weights_list,
        "weights_meta": {"computed_by": "tucoopy-py", **weights_meta},
        "lp": bal.lp.to_dict() if bal.lp is not None else None,
        "lp_explanation": explain_linprog(bal.lp) if bal.lp is not None else None,
    }
    lc = least_core(game, tol=tol)
    out["least_core"] = {
        "epsilon": float(lc.epsilon),
        "x": [float(v) for v in lc.x],
        "tight": list(lc.tight) if lc.tight is not None else None,
        "dual_weights": {int(k): float(v) for k, v in (lc.dual_weights or {}).items()} or None,
        "lp": lc.lp.to_dict() if lc.lp is not None else None,
        "lp_explanation": explain_linprog(lc.lp) if lc.lp is not None else None,
    }
    return out


__all__ = [
    "LinprogDiagnostics",
    "linprog_diagnostics",
    "explain_linprog",
    "build_lp_explanations",
]
