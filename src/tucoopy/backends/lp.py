"""
Linear-programming backend adapter.

This module provides the *public* LP adapter used by the rest of the library.
The default implementation targets SciPy (``scipy.optimize.linprog``) when
available.

If SciPy is not available or you explicitly want an alternative solver, this
module can also use PuLP as a fallback backend (enabled via a separate optional
extra).

Notes
-----
The adapter is intentionally small: other modules should depend only on
`linprog_solve` and the result dataclasses, not directly on SciPy.

Warnings
--------
- This module requires an LP solver backend at runtime.
  - Recommended: install SciPy with `pip install "tucoopy[lp]"` (uses `scipy.optimize.linprog` / HiGHS).
  - Alternative: install PuLP with `pip install "tucoopy[lp_alt]"` (uses CBC via PuLP).
- If neither SciPy nor PuLP is available, functions that require LP will raise a
  `MissingOptionalDependencyError` (from `tucoopy.backends.optional_deps`).
"""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, log2
from typing import Any

from .lp_scipy import SciPyLPBackend
from .optional_deps import require_module
from ..base.exceptions import InvalidParameterError, MissingOptionalDependencyError, NotSupportedError

@dataclass(frozen=True)
class LinprogFailure(RuntimeError):
    """
    Exception for linear programming failure.

    Attributes
    ----------
    message : str
        Error message.
    status : int, optional
        Solver status code.

    Examples
    --------
    >>> try:
    ...     raise LinprogFailure("LP error", status=1)
    ... except LinprogFailure as e:
    ...     print(str(e))
    LP error (status=1)
    """
    message: str
    status: int | None = None

    def __str__(self) -> str:  # pragma: no cover
        if self.status is None:
            return self.message
        return f"{self.message} (status={self.status})"

@dataclass
class _VectorLike:
    """
    Structure for LP solution variable vector.

    Attributes
    ----------
    values : list of float
        Variable values.

    Examples
    --------
    >>> v = _VectorLike([1.0, 2.0])
    >>> v.tolist()
    [1.0, 2.0]
    """
    values: list[float]

    def tolist(self) -> list[float]:
        """
        Return the values as a list.
        """
        return list(self.values)

    def __len__(self) -> int:  # pragma: no cover
        return len(self.values)

    def __iter__(self):  # pragma: no cover
        return iter(self.values)

    def __getitem__(self, idx: int) -> float:  # pragma: no cover
        return self.values[idx]

@dataclass
class _ConstraintInfo:
    """Residuals and dual values, mirroring the attributes of SciPy's `OptimizeResult`."""
    residual: _VectorLike
    marginals: _VectorLike


@dataclass
class LinprogResult:
    """
    Result of a linear programming call.

    Attributes
    ----------
    success : bool
        Indicates if the solution was optimal.
    status : int
        Solver status code.
    message : str
        Solver message.
    x : _VectorLike
        Solution variable vector.
    fun : float, optional
        Objective function value.
    ineqlin, eqlin : _ConstraintInfo, optional
        Residuals and dual values (same sign convention as SciPy) for the
        inequality and equality constraints, when the solver provides them.

    Examples
    --------
    >>> LinprogResult(True, 0, "Optimal", _VectorLike([1.0, 2.0]), fun=3.0)
    LinprogResult(success=True, status=0, message='Optimal', x=_VectorLike(values=[1.0, 2.0]), fun=3.0, ineqlin=None, eqlin=None)
    """
    success: bool
    status: int
    message: str
    x: _VectorLike
    fun: float | None = None
    ineqlin: _ConstraintInfo | None = None
    eqlin: _ConstraintInfo | None = None

def _get_scipy_solver():
    """
    Return the solver function from the SciPy backend.
    """
    return SciPyLPBackend().solve

def _get_scipy_solver_module() -> Any:
    """
    Import SciPy's optimizer, raising MissingOptionalDependencyError if absent.
    """
    return require_module("scipy.optimize", extra="lp", context="LP routines")

def _get_pulp():
    """
    Return the PuLP module for the alternative backend.
    """
    return require_module("pulp", extra="lp_alt", context="LP routines")

def _normalize_bounds(bounds: Any, n: int) -> list[tuple[float | None, float | None]]:
    """
    Normalize variable bounds to a format accepted by the solver.

    Parameters
    ----------
    bounds : Any
        Variable bounds.
    n : int
        Number of variables.

    Returns
    -------
    list of tuple
        List of (lb, ub) pairs for each variable.

    Raises
    ------
    InvalidParameterError
        If the bounds format is invalid.
    """
    if bounds is None:
        return [(0.0, None) for _ in range(n)]
    if isinstance(bounds, tuple) and len(bounds) == 2:
        lb, ub = bounds
        return [(lb, ub) for _ in range(n)]
    if isinstance(bounds, list) and len(bounds) > 0 and isinstance(bounds[0], (tuple, list)):
        out = []
        for b in bounds:
            if not isinstance(b, (tuple, list)) or len(b) != 2:
                raise InvalidParameterError("bounds must be None, a (lb, ub) pair, or a list of (lb, ub) pairs")
            out.append((b[0], b[1]))
        if len(out) != n:
            raise InvalidParameterError("bounds must have one (lb, ub) pair per variable")
        return out
    if isinstance(bounds, list) and len(bounds) == 2:
        lb, ub = bounds[0], bounds[1]
        return [(lb, ub) for _ in range(n)]
    raise InvalidParameterError("bounds must be None, a (lb, ub) pair, or a list of (lb, ub) pairs")

# Status codes are stable across PuLP versions (the lookup table is not exported by PuLP >= 4).
_PULP_STATUS = {
    1: "Optimal",
    0: "Not Solved",
    -1: "Infeasible",
    -2: "Unbounded",
    -3: "Undefined",
}


def _get_pulp_solver(pulp: Any) -> Any:
    """
    Pick an installed LP solver that PuLP can drive and that reports duals.

    PuLP < 4 bundles CBC (``PULP_CBC_CMD``). From PuLP 4 on, solvers are separate
    installs (e.g. ``pip install "pulp[cbc]"``).
    """
    for name in ("PULP_CBC_CMD", "COIN_CMD", "HiGHS"):
        factory = getattr(pulp, name, None)
        if factory is None:
            continue
        solver = factory(msg=False)
        if solver.available():
            return solver
    raise MissingOptionalDependencyError(
        "PuLP is installed but no LP solver was found. "
        "Install one with: pip install \"tucoopy[lp_alt]\""
    )


def _linprog_solve_pulp(
    c: Any,
    *,
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    bounds: Any = None,
    options: dict[str, Any] | None = None,
    require_success: bool = True,
    context: str | None = None,
) -> LinprogResult:
    """
    Solve an LP problem using the PuLP backend.

    Parameters
    ----------
    c : Any
        Objective function coefficients.
    A_ub, b_ub : Any, optional
        Inequality constraint matrix and vector.
    A_eq, b_eq : Any, optional
        Equality constraint matrix and vector.
    bounds : Any, optional
        Variable bounds.
    options : dict, optional
        Additional options (not supported).
    require_success : bool, default=True
        If True, raise exception if no optimal solution is found.
    context : str, optional
        Context message for error.

    Returns
    -------
    LinprogResult
        Result from the PuLP solver.

    Raises
    ------
    LinprogFailure
        If no optimal solution is found.
    NotSupportedError
        If options are passed (not supported).
    """
    pulp = _get_pulp()
    if options:
        raise NotSupportedError("pulp backend does not support options yet")
    c_list = [float(v) for v in c]
    n = len(c_list)
    norm_bounds = _normalize_bounds(bounds, n)
    prob = pulp.LpProblem("linprog", pulp.LpMinimize)
    xs = []
    for i, (lb, ub) in enumerate(norm_bounds):
        # PuLP >= 4 creates variables through the problem itself.
        make = getattr(prob, "add_variable", None) or pulp.LpVariable
        xs.append(make(f"x{i}", lowBound=lb, upBound=ub))
    prob += pulp.lpSum(c_list[i] * xs[i] for i in range(n))
    ub_constraints: list[Any] = []
    if A_ub is not None:
        for r in range(len(A_ub)):
            ub_constraints.append(
                pulp.lpSum(float(A_ub[r][j]) * xs[j] for j in range(n)) <= float(b_ub[r])
            )
    eq_constraints: list[Any] = []
    if A_eq is not None:
        for r in range(len(A_eq)):
            eq_constraints.append(
                pulp.lpSum(float(A_eq[r][j]) * xs[j] for j in range(n)) == float(b_eq[r])
            )
    # PuLP >= 4 returns the stored constraint (which carries the dual values);
    # older versions store and return nothing, keeping our object live.
    ub_constraints = [prob.addConstraint(con) or con for con in ub_constraints]
    eq_constraints = [prob.addConstraint(con) or con for con in eq_constraints]

    solver = _get_pulp_solver(pulp)
    outcome = prob.solve(solver)
    # PuLP >= 4 returns a stats object; older versions return the status code.
    status_code = int(getattr(outcome, "status", outcome))
    status_str = _PULP_STATUS.get(status_code, str(status_code))
    success = status_str == "Optimal"
    # Without an optimum the solver may leave variables unset (None).
    x_vals = [float(v.varValue) if v.varValue is not None else float("nan") for v in xs]
    objective = pulp.value(prob.objective) if success else None

    def info(constraints: list[Any]) -> _ConstraintInfo | None:
        if not success or any(con.pi is None for con in constraints):
            return None
        return _ConstraintInfo(
            residual=_VectorLike([-float(con.value()) for con in constraints]),
            marginals=_VectorLike([float(con.pi) for con in constraints]),
        )

    res = LinprogResult(
        success=success,
        status=int(status_code),
        message=str(status_str),
        x=_VectorLike(x_vals),
        fun=float(objective) if objective is not None else None,
        ineqlin=info(ub_constraints),
        eqlin=info(eq_constraints),
    )
    if require_success and not success:
        prefix = f"{context}: " if context else ""
        raise LinprogFailure(prefix + res.message, status=res.status)
    return res

def _power_of_two(*groups: Any) -> float:
    """Power of two close to the largest absolute value (dividing by it adds no rounding error)."""
    top = max(
        (abs(float(v)) for group in groups if group is not None for v in group if v is not None and isfinite(v)),
        default=0.0,
    )
    return 2.0 ** round(log2(top)) if top > 0.0 else 1.0


def _divide(values: Any, factor: float) -> Any:
    return None if values is None else [None if v is None else float(v) / factor for v in values]


def _undo_scaling(res: Any, *, size: float, cost: float) -> None:
    def times(v: Any, k: float) -> Any:
        return _VectorLike([x * k for x in v.values]) if isinstance(v, _VectorLike) else v * k

    if getattr(res, "x", None) is not None:
        res.x = times(res.x, size)
    if getattr(res, "fun", None) is not None:
        res.fun = res.fun * size * cost
    for name in ("ineqlin", "eqlin", "lower", "upper"):
        info = getattr(res, name, None)
        if info is not None and getattr(info, "marginals", None) is not None:
            info.residual = times(info.residual, size)
            info.marginals = times(info.marginals, cost)
    if getattr(res, "slack", None) is not None:
        res.slack = res.slack * size
    if getattr(res, "con", None) is not None:
        res.con = res.con * size


def linprog_solve(
    c: Any,
    *,
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    bounds: Any = None,
    backend: str = "auto",
    method: str = "highs",
    options: dict[str, Any] | None = None,
    require_success: bool = True,
    context: str | None = None,
):
    """
    Wrapper to solve LP problems with SciPy or PuLP backend.

    Parameters
    ----------
    c : Any
        Objective function coefficients.
    A_ub, b_ub : Any, optional
        Inequality constraint matrix and vector.
    A_eq, b_eq : Any, optional
        Equality constraint matrix and vector.
    bounds : Any, optional
        Variable bounds.
    backend : str, default='auto'
        Backend to use ('auto', 'scipy' or 'pulp'). 'auto' uses SciPy when it is
        installed and falls back to PuLP otherwise.
    method : str, default='highs'
        Solver method (SciPy only).
    options : dict, optional
        Additional options for the solver.
    require_success : bool, default=True
        If True, raise exception if no optimal solution is found.
    context : str, optional
        Context message for error.

    Returns
    -------
    LinprogResult or SciPy solver result
        Result from the chosen solver.

    Warnings
    --------
    - When `backend="scipy"`, SciPy must be installed (`pip install "tucoopy[lp]"`).
    - When `backend="pulp"`, PuLP must be installed (`pip install "tucoopy[lp_alt]"`).
    - This adapter intentionally exposes a minimal contract; callers should not
      depend on SciPy-specific fields unless they explicitly require the SciPy backend.

    Raises
    ------
    LinprogFailure
        If no optimal solution is found.
    InvalidParameterError
        If backend is unknown or options are invalid.

    Examples
    --------
    Maximize $x + 2y$ subject to $x + y \\leq 2$ and $x, y \\geq 0$:

    >>> res = linprog_solve([-1, -2], A_ub=[[1, 1]], b_ub=[2])
    >>> [round(v, 6) for v in res.x.tolist()], round(res.fun, 6)
    ([0.0, 2.0], -4.0)
    """
    backend = str(backend).strip().lower()
    if backend == "auto":
        backend = "scipy"
        try:
            _get_scipy_solver_module()
        except MissingOptionalDependencyError:
            try:
                _get_pulp()
                backend = "pulp"
            except MissingOptionalDependencyError:
                pass  # report the recommended backend (SciPy) as missing
    if backend not in ("scipy", "pulp"):
        raise InvalidParameterError(f"backend must be one of: 'auto', 'scipy', 'pulp' (got {backend!r})")

    # Solvers use absolute tolerances (about 1e-7), so the data are brought to order 1 first.
    norm_bounds = _normalize_bounds(bounds, len(c))
    size = _power_of_two(b_ub, b_eq, [v for pair in norm_bounds for v in pair])
    cost = _power_of_two(c)
    data: dict[str, Any] = {
        "A_ub": A_ub,
        "b_ub": _divide(b_ub, size),
        "A_eq": A_eq,
        "b_eq": _divide(b_eq, size),
        "bounds": [tuple(_divide(pair, size)) for pair in norm_bounds],
        "options": options,
    }
    if backend == "pulp":
        res = _linprog_solve_pulp(_divide(c, cost), require_success=False, context=context, **data)
    else:
        res = _get_scipy_solver()(_divide(c, cost), method=method, **data)
    if require_success and not getattr(res, "success", False):
        msg = str(getattr(res, "message", "linprog failed"))
        prefix = f"{context}: " if context else ""
        raise LinprogFailure(prefix + msg, status=getattr(res, "status", None))
    _undo_scaling(res, size=size, cost=cost)
    return res


__all__ = ["LinprogFailure", "LinprogResult", "linprog_solve"]


