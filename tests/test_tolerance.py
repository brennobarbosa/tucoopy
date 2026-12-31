"""Tolerances, scale of the data, the Chebyshev center and error messages."""

from __future__ import annotations

from math import inf, nan, sqrt
from random import Random

import pytest

from tucoopy import Game
from tucoopy.backends import linprog_solve
from tucoopy.base.exceptions import InvalidGameError, InvalidParameterError, NotSupportedError
from tucoopy.base.tolerance import margin
from tucoopy.diagnostics import check_allocation, is_efficient, is_imputation, is_in_core
from tucoopy.geometry import (
    BargainingSet,
    Core,
    CoreCover,
    ImputationSet,
    KernelSet,
    MasColellBargainingSet,
    LeastCore,
    PolyhedralSet,
    PreKernelSet,
    ReasonableSet,
    least_core_epsilon_star,
    prekernel,
    project_to_imputation,
)
from tucoopy.properties import balancedness_check, is_convex, is_superadditive
from tucoopy.solutions import modiclus, nucleolus, prenucleolus, shapley_value, tau_value

SCALES = [1e-6, 1e-3, 1e3, 1e6, 1e9]


def _convex_values(n: int, seed: int) -> dict[int, float]:
    r = Random(seed)
    w = [r.uniform(1, 3) for _ in range(n)]
    return {S: sum(w[i] for i in range(n) if S >> i & 1) ** 2 for S in range(1 << n)}


def _random_values(n: int, seed: int) -> dict[int, float]:
    r = Random(seed)
    return {S: r.uniform(0, 3) * S.bit_count() if S.bit_count() > 1 else 0.0 for S in range(1 << n)}


VALUES = [_convex_values(4, 1), _convex_values(3, 2), _random_values(4, 3), _random_values(4, 4)]


def _pair(values: dict[int, float], scale: float) -> tuple[Game, Game]:
    n = (len(values) - 1).bit_length()
    return Game(n, values), Game(n, {S: scale * v for S, v in values.items()})


# --- scale -------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("values", VALUES)
def test_solutions_follow_the_unit_of_the_game(values: dict[int, float], scale: float) -> None:
    pytest.importorskip("scipy")
    g, h = _pair(values, scale)
    for f in (
        lambda G: nucleolus(G).x,
        lambda G: prenucleolus(G).x,
        lambda G: modiclus(G).x,
        lambda G: [least_core_epsilon_star(G)],
        lambda G: project_to_imputation(G, shapley_value(G)).x,
    ):
        assert [v / scale for v in f(h)] == pytest.approx(f(g), abs=1e-6)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("values", VALUES)
def test_sets_follow_the_unit_of_the_game(values: dict[int, float], scale: float) -> None:
    pytest.importorskip("scipy")
    g, h = _pair(values, scale)
    for cls in (Core, LeastCore, ImputationSet, ReasonableSet, CoreCover):
        a, b = cls(g).vertices(), cls(h).vertices()
        assert len(a) == len(b), cls.__name__
        assert all(cls(h).contains(x) for x in b), cls.__name__
    x = nucleolus(h).x
    assert KernelSet(h).contains(x)
    assert BargainingSet(h).contains(x)
    for check in (is_convex, is_superadditive, lambda G: balancedness_check(G).core_nonempty):
        assert check(g) == check(h)


@pytest.mark.parametrize("backend", ["scipy", "pulp"])
def test_lp_with_large_and_small_data(backend: str) -> None:
    pytest.importorskip(backend)
    for size in (1e-9, 1.0, 1e9):
        for cost in (1e-9, 1.0, 1e9):
            # max 2x + y  subject to  x + y <= 3, x <= 2, x, y >= 0  has optimum (2, 1).
            res = linprog_solve(
                [-2 * cost, -cost], A_ub=[[1, 1]], b_ub=[3 * size], bounds=[(0, 2 * size), (0, None)], backend=backend
            )
            assert [v / size for v in res.x.tolist()] == pytest.approx([2, 1])
            assert res.fun / (size * cost) == pytest.approx(-5)
            assert res.ineqlin.marginals.tolist()[0] / cost == pytest.approx(-1)


# --- tol ---------------------------------------------------------------------------------


def test_margin_covers_rounding_errors_only() -> None:
    g = Game.from_coalitions(n_players=2, values={3: 0.3})
    assert is_efficient(g, [0.1, 0.2])
    assert not is_efficient(g, [0.1, 0.2], tol=0)  # 0.1 + 0.2 != 0.3 in floating point
    big = Game.from_coalitions(n_players=2, values={3: 1e9})
    assert is_efficient(big, [5e8, 5e8 + 1e-3])
    assert not is_efficient(big, [5e8, 5e8 + 1.0])


def test_tol_is_in_the_unit_of_the_game() -> None:
    g = Game.from_coalitions(n_players=3, values={7: 100.0})
    x = [33.33, 33.33, 33.33]
    assert not is_imputation(g, x) and not is_in_core(g, x) and not Core(g).contains(x)
    assert is_imputation(g, x, tol=0.02) and is_in_core(g, x, tol=0.02) and Core(g).contains(x, tol=0.02)
    assert margin(0.0, 1e9) == 0.0


# --- Chebyshev center ----------------------------------------------------------------------


def _radius(P: PolyhedralSet) -> float:
    ball = P.chebyshev_center()
    assert ball is not None
    assert P.contains(ball[0], tol=1e-7)
    return ball[1]


def test_chebyshev_center() -> None:
    pytest.importorskip("scipy")
    H = PolyhedralSet.from_hrep
    pos2, pos3 = [(0.0, None)] * 2, [(0.0, None)] * 3
    # Incircle of the triangle with legs 1, and of the equilateral triangle with side sqrt(2).
    assert _radius(H(A_ub=[[1, 1]], b_ub=[1], bounds=pos2)) == pytest.approx(1 - 1 / sqrt(2))
    assert _radius(H(A_eq=[[1, 1, 1]], b_eq=[1], bounds=pos3)) == pytest.approx(1 / sqrt(6))
    # Adding a redundant equality, or writing it as two inequalities, changes nothing.
    assert _radius(H(A_eq=[[1, 1, 1], [2, 2, 2]], b_eq=[1, 2], bounds=pos3)) == pytest.approx(1 / sqrt(6))
    assert _radius(H(A_ub=[[1, 1, 1], [-1, -1, -1]], b_ub=[1, -1], bounds=pos3)) == pytest.approx(1 / sqrt(6))
    # A point, an unbounded set with balls of any size, a strip and the empty set.
    assert _radius(H(A_ub=[[1, 1]], b_ub=[0], bounds=pos2)) == pytest.approx(0)
    assert _radius(H(A_ub=[[1, 0]], b_ub=[1])) == inf
    assert _radius(H(A_ub=[[1, 0], [-1, 0]], b_ub=[1, 1])) == pytest.approx(1)
    assert H(A_ub=[[1, 0], [-1, 0]], b_ub=[-1, -1]).chebyshev_center() is None


# --- prekernel -----------------------------------------------------------------------------


def test_prekernel_result_belongs_to_the_prekernel() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    r = Random(7)
    for _ in range(150):
        n = r.choice([3, 4])
        g = Game(n, {S: r.uniform(0, 3) * S.bit_count() if S else 0.0 for S in range(1 << n)})
        res = prekernel(g)
        assert PreKernelSet(g).contains(res.x, tol=1e-6), g.v
        assert res.residual <= 1e-6


# --- error messages ------------------------------------------------------------------------


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_game_rejects_values_that_are_not_finite(value: float) -> None:
    with pytest.raises(InvalidGameError, match="finite"):
        Game.from_coalitions(n_players=2, values={3: value})


def test_wrong_length_gives_the_same_message_everywhere() -> None:
    g = Game.from_coalitions(n_players=3, values={7: 1.0})
    for f in (
        lambda x: is_efficient(g, x),
        lambda x: is_imputation(g, x),
        lambda x: is_in_core(g, x),
        lambda x: Core(g).contains(x),
        lambda x: ImputationSet(g).contains(x),
        lambda x: ReasonableSet(g).contains(x),
        lambda x: check_allocation(g, x),
        lambda x: KernelSet(g).check(x),
        lambda x: BargainingSet(g).check(x),
        lambda x: project_to_imputation(g, x),
    ):
        with pytest.raises(InvalidParameterError, match=r"must have one entry per (player|variable) \(expected 3, got 2\)"):
            f([0.5, 0.5])


@pytest.mark.parametrize("x", [[float("nan"), 1.0], [float("inf"), float("-inf")]])
def test_allocations_with_values_that_are_not_finite_are_rejected(x: list[float]) -> None:
    g = Game.from_coalitions(n_players=2, values={3: 1})
    for S in (Core, ImputationSet, ReasonableSet, BargainingSet, MasColellBargainingSet):
        with pytest.raises(InvalidParameterError, match="finite"):
            S(g).contains(x)


def test_limits_name_the_parameter_that_raises_them() -> None:
    g = Game(8, {S: float(S.bit_count() ** 2) for S in range(256)})
    for f, parameter in (
        (lambda: Core(g).vertices(), "max_players"),
        (lambda: Core(g).poly.extreme_points(), "max_dim"),
        (lambda: BargainingSet(g).check(tau_value(g)), "n_max"),
    ):
        with pytest.raises(NotSupportedError, match=rf"limit is \d+ \(got 8\)\. Pass a larger `{parameter}`"):
            f()
