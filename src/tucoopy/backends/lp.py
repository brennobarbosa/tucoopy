"""
Linear programs, solved by HiGHS.

The rest of the library calls `linprog_solve` and never the solver itself. The solver comes from the package
``highspy``, which is optional: install it with ``pip install "tucoopy[lp]"``. Without it, the functions that need
linear programming raise `MissingOptionalDependencyError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite, log2
from typing import Any

from .optional_deps import require_module
from ..base.exceptions import InvalidParameterError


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


@dataclass(frozen=True)
class ConstraintInfo:
    """
    How the optimal solution treats a group of constraints.

    Attributes
    ----------
    residual : numpy.ndarray
        Right-hand side minus left-hand side of each constraint. Zero means that the constraint is tight.
    marginals : numpy.ndarray
        Dual values: how much the optimal cost changes per unit added to the right-hand side.
    """

    residual: Any
    marginals: Any


@dataclass(frozen=True)
class LinprogResult:
    """
    Result of a linear program.

    Attributes
    ----------
    success : bool
        Whether an optimal solution was found. Otherwise the fields after `message` are None.
    status : int
        0: optimal, 1: stopped at a limit of time or iterations, 2: no solution exists, 3: the cost has no lower limit,
        4: any other outcome.
    message : str
        Outcome in the words of the solver.
    x : numpy.ndarray, optional
        Optimal solution.
    fun : float, optional
        Optimal cost.
    ineqlin, eqlin : ConstraintInfo, optional
        Residuals and dual values of the inequalities and of the equalities.

    Examples
    --------
    >>> res = linprog_solve([1], A_ub=[[1], [-1]], b_ub=[0, -1], require_success=False)
    >>> res.success, res.status, res.message
    (False, 2, 'Infeasible')
    """

    success: bool
    status: int
    message: str
    x: Any = None
    fun: float | None = None
    ineqlin: ConstraintInfo | None = None
    eqlin: ConstraintInfo | None = None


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


def _status_code(highspy: Any, status: Any) -> int:
    """Number that `LinprogResult.status` gives to an outcome of HiGHS."""
    outcome = highspy.HighsModelStatus
    codes = {
        outcome.kOptimal: 0,
        outcome.kIterationLimit: 1,
        outcome.kTimeLimit: 1,
        outcome.kInfeasible: 2,
        outcome.kUnbounded: 3,
    }
    return codes.get(status, 4)


def _power_of_two(values: Any) -> float:
    """Power of two close to the largest finite absolute value (dividing by it adds no rounding error)."""
    top = max((abs(float(v)) for v in values if isfinite(v)), default=0.0)
    return 2.0 ** round(log2(top)) if top > 0.0 else 1.0


def linprog_solve(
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
    Minimize a linear cost subject to linear constraints.

    The problem is to minimize $c \\cdot x$ subject to $A_{ub} x \\leq b_{ub}$, $A_{eq} x = b_{eq}$ and the bounds of
    each variable.

    Parameters
    ----------
    c : array_like
        Cost of each variable.
    A_ub, b_ub : array_like, optional
        Matrix (dense) and right-hand side of the inequalities.
    A_eq, b_eq : array_like, optional
        Matrix (dense) and right-hand side of the equalities.
    bounds : optional
        A pair (lower, upper) for all variables, or a list with one pair per variable. None in a pair means no limit.
        Without `bounds`, the variables are non-negative.
    options : dict, optional
        Options of HiGHS, by name, such as ``{"time_limit": 10.0}``.
    require_success : bool, default=True
        Raise an exception if there is no optimal solution.
    context : str, optional
        Name of the calculation, shown in error messages.

    Returns
    -------
    LinprogResult
        Solution, optimal cost and dual values.

    Raises
    ------
    LinprogFailure
        If no optimal solution is found and `require_success` is True.
    InvalidParameterError
        If the data have the wrong shape or are not numbers, or if HiGHS rejects an option.
    MissingOptionalDependencyError
        If ``highspy`` is not installed.

    Examples
    --------
    Maximize $x + 2y$ subject to $x + y \\leq 2$ and $x, y \\geq 0$:

    >>> res = linprog_solve([-1, -2], A_ub=[[1, 1]], b_ub=[2])
    >>> res.x.tolist(), res.fun
    ([0.0, 2.0], -4.0)
    """
    highspy = require_module("highspy", extra="lp", context=context or "LP routines")
    np = require_module("numpy", extra="lp", context=context or "LP routines")
    prefix = f"{context}: " if context else ""

    costs = np.asarray(c, dtype=float)
    n = len(costs)

    def constraints(A: Any, b: Any) -> tuple[Any, Any]:
        rhs = np.asarray([] if b is None else b, dtype=float)
        matrix = np.zeros((0, n)) if A is None or len(A) == 0 else np.asarray(A, dtype=float)
        if matrix.shape != (len(rhs), n):
            raise InvalidParameterError(
                f"{prefix}expected a matrix with {len(rhs)} rows and {n} columns, got shape {matrix.shape}"
            )
        return matrix, rhs

    A_ub, b_ub = constraints(A_ub, b_ub)
    A_eq, b_eq = constraints(A_eq, b_eq)
    A, b = np.vstack([A_ub, A_eq]), np.concatenate([b_ub, b_eq])
    pairs = _normalize_bounds(bounds, n)
    lower = np.array([-inf if lb is None else lb for lb, _ in pairs], dtype=float)
    upper = np.array([inf if ub is None else ub for _, ub in pairs], dtype=float)
    if not (np.isfinite(A).all() and np.isfinite(b).all() and np.isfinite(costs).all()):
        raise InvalidParameterError(f"{prefix}the coefficients of a linear program must be finite")
    if np.isnan(lower).any() or np.isnan(upper).any():
        raise InvalidParameterError(f"{prefix}bounds must not be nan")

    # HiGHS uses absolute tolerances (about 1e-7), so the data are brought to order 1 first.
    size = _power_of_two([*b, *lower, *upper])
    cost = _power_of_two(costs)

    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, len(b)
    lp.col_cost_ = costs / cost
    lp.col_lower_, lp.col_upper_ = lower / size, upper / size
    lp.row_lower_ = np.concatenate([np.full(len(b_ub), -inf), b_eq / size])
    lp.row_upper_ = b / size
    # The matrix goes row by row: the entries that are not zero, their columns and where each row starts.
    rows, columns = np.nonzero(A)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.searchsorted(rows, np.arange(len(b) + 1))
    lp.a_matrix_.index_ = columns
    lp.a_matrix_.value_ = A[rows, columns]

    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    for name, value in (options or {}).items():
        if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise InvalidParameterError(f"{prefix}HiGHS does not accept the option {name!r} with value {value!r}")
    solver.passModel(lp)
    solver.run()

    outcome = solver.getModelStatus()
    status, message = _status_code(highspy, outcome), solver.modelStatusToString(outcome)
    if status != 0:
        if require_success:
            raise LinprogFailure(prefix + message, status=status)
        return LinprogResult(False, status, message)

    solution = solver.getSolution()
    x = np.array(solution.col_value) * size
    residual = b - A @ x
    marginals = np.array(solution.row_dual) * cost
    m = len(b_ub)
    return LinprogResult(
        success=True,
        status=status,
        message=message,
        x=x,
        fun=float(costs @ x),
        ineqlin=ConstraintInfo(residual[:m], marginals[:m]),
        eqlin=ConstraintInfo(residual[m:], marginals[m:]),
    )


__all__ = ["ConstraintInfo", "LinprogFailure", "LinprogResult", "linprog_solve"]
