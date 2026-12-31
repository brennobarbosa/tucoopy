"""Vertex enumeration, checked against exact arithmetic and against known counts."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import factorial
from random import Random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import NotSupportedError
from tucoopy.geometry import Core, PolyhedralSet
from tucoopy.geometry.core_set import core_polyhedron


def _solve_exact(rows: list[list[Fraction]], dim: int) -> list[Fraction] | None:
    M = [row[:] for row in rows]
    for col in range(dim):
        pivot = next((r for r in range(col, dim) if M[r][col] != 0), None)
        if pivot is None:
            return None
        M[col], M[pivot] = M[pivot], M[col]
        M[col] = [v / M[col][col] for v in M[col]]
        for r in range(dim):
            if r != col and M[r][col] != 0:
                M[r] = [a - M[r][col] * b for a, b in zip(M[r], M[col])]
    return [M[r][dim] for r in range(dim)]


def _exact_vertices(P: PolyhedralSet) -> set[tuple[float, ...]]:
    """Every intersection of `n` independent constraints that is feasible, in exact arithmetic."""
    n = P.n_vars
    A, b = P._hrep_with_bounds_as_ub()
    ub = [[Fraction(v) for v in row] + [Fraction(c)] for row, c in zip(A, b)]
    eq = [[Fraction(v) for v in row] + [Fraction(c)] for row, c in zip(P.A_eq, P.b_eq)]
    out = set()
    for chosen in combinations(ub, n - len(eq)):
        x = _solve_exact(eq + list(chosen), n)
        if x is None:
            continue
        if all(sum(a * v for a, v in zip(row, x)) <= row[n] for row in ub):
            out.add(tuple(round(float(v), 7) + 0.0 for v in x))
    return out


def _rounded(points: list[list[float]]) -> set[tuple[float, ...]]:
    return {tuple(round(v, 7) + 0.0 for v in p) for p in points}


def _convex_game(n: int, *, scale: float = 1.0, seed: int = 0) -> Game:
    rng = Random(seed)
    w = [1 + rng.random() for _ in range(n)]
    return Game(
        n, {S: scale * sum(w[i] for i in range(n) if S >> i & 1) ** 2 for S in range(1 << n)}
    )


def test_core_vertices_match_exact_arithmetic_on_degenerate_games() -> None:
    # Small integer values make many constraints meet at the same vertex.
    rng = Random(1)
    nonempty = 0
    for _ in range(60):
        n = rng.choice([2, 3, 3, 4])
        v = {S: float(rng.randint(0, 2 * S.bit_count())) for S in range(1 << n)}
        v[(1 << n) - 1] += rng.randint(0, 2 * n)
        P = core_polyhedron(Game(n, {**v, 0: 0.0}))
        found = P.extreme_points()
        assert _rounded(found) == _exact_vertices(P)
        assert len(found) == len(_rounded(found))
        nonempty += bool(found)
    assert nonempty > 20


def test_vertices_of_random_polyhedra_match_exact_arithmetic() -> None:
    rng = Random(2)
    for _ in range(80):
        n = rng.choice([1, 2, 3])
        A = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(rng.randint(1, 6))]
        P = PolyhedralSet.from_hrep(
            A_ub=A,
            b_ub=[rng.randint(0, 3) for _ in A],
            bounds=[(rng.choice([None, 0, -1]), rng.choice([None, 2])) for _ in range(n)],
        )
        assert _rounded(P.extreme_points()) == _exact_vertices(P)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_core_of_a_strictly_convex_game_has_one_vertex_per_order(n: int) -> None:
    assert len(Core(_convex_game(n)).vertices()) == factorial(n)


@pytest.mark.parametrize("scale", [1e-6, 1e3, 1e6, 1e9])
def test_no_vertex_is_lost_when_the_values_are_large_or_small(scale: float) -> None:
    reference = Core(_convex_game(4)).vertices()
    scaled = Core(_convex_game(4, scale=scale)).vertices()
    assert len(scaled) == 24
    for x, y in zip(reference, scaled):
        assert y == pytest.approx([scale * v for v in x], rel=1e-8)


def test_points_that_are_not_vertices_are_not_returned() -> None:
    # x0 = 0 is implied by two inequalities; (0, -2, ...) only has three independent
    # tight constraints, but a floating-point solve of the singular system "finds" it.
    P = PolyhedralSet.from_hrep(
        A_ub=[
            [2.0, -1.0, 0.0, -1.0],
            [2.0, 2.0, 1.0, -0.8485896900327039],
            [0.0, -0.22472920218914805, 0.46746705743073447, -1.0],
            [1.0, 0.0, 0.5132141029294921, 0.0],
            [-0.8849577111593558, -0.4764409684952393, 2.0, 0.10676984690230928],
            [-0.6890770447655175, 0.9631325433324929, 1.0, 0.0],
            [0.970229529765092, 0.0, 0.0, 0.0],
        ],
        b_ub=[2.0, 0.0, 2.0, 0.7016173926331665, 2.0, 0.0, 0.0],
        bounds=[(0.0, None), (None, None), (None, 2.0), (None, 2.0)],
    )
    assert _rounded(P.extreme_points()) == _exact_vertices(P)


def test_polyhedra_without_vertices() -> None:
    half_plane = PolyhedralSet.from_hrep(A_ub=[[1, 0]], b_ub=[1])
    empty = PolyhedralSet.from_hrep(A_ub=[[1], [-1]], b_ub=[0, -1])
    inconsistent = PolyhedralSet.from_hrep(A_eq=[[1, 1], [1, 1]], b_eq=[0, 1])
    for P in (half_plane, empty, inconsistent):
        assert P.extreme_points() == []


def test_single_point_and_redundant_equalities() -> None:
    point = PolyhedralSet.from_hrep(A_eq=[[1, 0], [0, 1], [1, 1]], b_eq=[1, 2, 3])
    assert point.extreme_points() == [[1.0, 2.0]]
    outside = PolyhedralSet.from_hrep(A_eq=[[1, 0], [0, 1]], b_eq=[1, 2], bounds=[(0, 1), (0, 1)])
    assert outside.extreme_points() == []
    segment = PolyhedralSet.from_hrep(A_eq=[[1, 1], [2, 2]], b_eq=[1, 2], bounds=[(0, 1), (0, 1)])
    assert segment.extreme_points() == [[0.0, 1.0], [1.0, 0.0]]


def test_dimension_limit() -> None:
    with pytest.raises(NotSupportedError):
        PolyhedralSet.from_hrep(bounds=[(0, 1)] * 4).extreme_points(max_dim=3)


def test_hit_and_run_handles_redundant_equalities_and_single_points() -> None:
    segment = PolyhedralSet.from_hrep(A_eq=[[1, 1], [2, 2]], b_eq=[1, 2], bounds=[(0, 1), (0, 1)])
    pts = segment.sample_points_hit_and_run(200, start_point=[0.5, 0.5], seed=0)
    assert len(pts) == 200
    assert all(segment.contains(p) for p in pts)
    assert min(p[0] for p in pts) < 0.1 and max(p[0] for p in pts) > 0.9
    point = PolyhedralSet.from_hrep(A_eq=[[1, 0], [0, 1]], b_eq=[1, 2])
    assert point.sample_points_hit_and_run(3, start_point=[1, 2], seed=0) == [[1.0, 2.0]] * 3
