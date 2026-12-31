"""The adapter that sends linear programs to HiGHS."""

from __future__ import annotations

from math import inf, nan
from random import Random
from unittest import mock

import pytest

from tucoopy.backends import LinprogFailure, linprog_solve
from tucoopy.base.exceptions import InvalidParameterError, MissingOptionalDependencyError


def test_missing_solver_says_what_to_install() -> None:
    with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError("highspy")):
        with pytest.raises(MissingOptionalDependencyError, match=r"tucoopy\[lp\]"):
            linprog_solve([0.0], bounds=[(0.0, 1.0)], require_success=False)


def test_solution_and_dual_values() -> None:
    pytest.importorskip("highspy")
    # min x + 2y  subject to  x + y >= 3 (as <=), x - y = 1, x and y free.
    problem = {"A_ub": [[-1, -1]], "b_ub": [-3], "A_eq": [[1, -1]], "b_eq": [1], "bounds": (None, None)}
    res = linprog_solve([1, 2], **problem)
    assert res.success and res.status == 0
    assert res.x.tolist() == pytest.approx([2, 1])
    assert res.fun == pytest.approx(4)
    assert res.ineqlin.residual.tolist() == pytest.approx([0])
    # The dual values are the change of the cost per unit added to each right-hand side.
    assert res.ineqlin.marginals.tolist() == pytest.approx([-1.5])
    assert res.eqlin.marginals.tolist() == pytest.approx([-0.5])


@pytest.mark.parametrize(
    "bounds, x", [(None, [0, 3]), ((0, 2), [1, 2]), ([0, 2], [1, 2]), ([(None, None), (0, 1)], [2, 1])]
)
def test_bounds(bounds: object, x: list[float]) -> None:
    pytest.importorskip("highspy")
    # min x on the line x + y = 3: as much as possible goes to y.
    assert linprog_solve([1, 0], A_eq=[[1, 1]], b_eq=[3], bounds=bounds).x.tolist() == pytest.approx(x)


def test_outcomes_without_solution() -> None:
    pytest.importorskip("highspy")
    infeasible = {"A_ub": [[1], [-1]], "b_ub": [0, -1]}
    assert linprog_solve([1], **infeasible, require_success=False).status == 2
    assert linprog_solve([-1], require_success=False).status == 3
    res = linprog_solve([-1], A_ub=[[-1]], b_ub=[0], require_success=False)
    assert not res.success and res.x is None and res.fun is None
    with pytest.raises(LinprogFailure, match="my problem: Infeasible"):
        linprog_solve([1], **infeasible, context="my problem")


@pytest.mark.parametrize(
    "problem",
    [
        {"A_ub": [[1, 1]], "b_ub": [1]},  # two columns, one variable
        {"A_ub": [[1]], "b_ub": [1, 2]},
        {"A_ub": [[1]]},
        {"A_eq": [[1]], "b_eq": [nan]},
        {"A_ub": [[inf]], "b_ub": [1]},
        {"bounds": [(nan, 1)]},
        {"bounds": [(0, 1), (0, 1)]},
        {"options": {"no_such_option": 1}},
    ],
)
def test_invalid_problems(problem: dict[str, object]) -> None:
    pytest.importorskip("highspy")
    with pytest.raises(InvalidParameterError):
        linprog_solve([1], **problem)


def test_agrees_with_scipy() -> None:
    pytest.importorskip("highspy")
    optimize = pytest.importorskip("scipy.optimize")
    r = Random(3)
    for _ in range(60):
        n, m = r.randint(1, 5), r.randint(1, 8)
        problem = {
            "c": [r.uniform(-2, 1) for _ in range(n)],
            "A_ub": [[r.choice([-1, 0, 1, 2]) for _ in range(n)] for _ in range(m)],
            "b_ub": [r.uniform(-1, 3) for _ in range(m)],
            "A_eq": [[1.0] * n],
            "b_eq": [r.uniform(0, 3)],
        }
        ours, theirs = linprog_solve(**problem, require_success=False), optimize.linprog(**problem)
        assert ours.success == theirs.success
        if ours.success:
            assert ours.fun == pytest.approx(theirs.fun)
            assert ours.x.tolist() == pytest.approx(theirs.x.tolist(), abs=1e-7)
            assert ours.ineqlin.marginals.tolist() == pytest.approx(theirs.ineqlin.marginals.tolist(), abs=1e-7)
            assert ours.eqlin.marginals.tolist() == pytest.approx(theirs.eqlin.marginals.tolist(), abs=1e-7)
