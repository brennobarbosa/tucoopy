"""Bargaining set: inclusions known from the theory, and an independent search for objections."""

from __future__ import annotations

from itertools import product
from random import Random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import InvalidParameterError, NotSupportedError
from tucoopy.diagnostics import is_in_core
from tucoopy.geometry import Core
from tucoopy.geometry.bargaining_set import BargainingSet
from tucoopy.geometry.sampling import sample_imputation_set


def _zero_normalized_game(n: int, rng: Random) -> Game:
    v = {S: float(rng.randint(0, 10)) if S.bit_count() > 1 else 0.0 for S in range(1 << n)}
    v[(1 << n) - 1] = float(rng.randint(8, 14))
    return Game(n, v)


def _has_justified_objection_on_grid(g: Game, x: list[float], step: float) -> bool:
    """Search a grid of objections, following the definition literally."""
    n = g.n_players
    coalitions = range(1, 1 << n)

    def pay(S: int, z: list[float]) -> float:
        return sum(z[k] for k in range(n) if S >> k & 1)

    for i, j in product(range(n), repeat=2):
        if i == j:
            continue
        for S in coalitions:
            if not S >> i & 1 or S >> j & 1:
                continue
            surplus = g.value(S) - pay(S, x)
            members = [k for k in range(n) if S >> k & 1]
            if surplus <= step * len(members):
                continue
            units = int(surplus / step + 1e-9)
            for extra in product(range(1, units + 1), repeat=len(members)):
                if sum(extra) > units:
                    continue
                y = x[:]
                for k, e in zip(members, extra):
                    y[k] = x[k] + e * step
                countered = any(
                    T >> j & 1
                    and not T >> i & 1
                    and sum((y if S >> k & 1 else x)[k] for k in range(n) if T >> k & 1)
                    <= g.value(T) + 1e-9
                    for T in coalitions
                )
                if not countered:
                    return True
    return False


def test_agrees_with_a_literal_search_for_objections() -> None:
    rng = Random(0)
    outcomes = set()
    for _ in range(40):
        g = _zero_normalized_game(3, rng)
        a = rng.randint(0, int(g.value(7)))
        b = rng.randint(0, int(g.value(7)) - a)
        x = [float(a), float(b), g.value(7) - a - b]
        inside = BargainingSet(g).contains(x)
        # Data are integers, so a justified objection, if any, exists on a fine enough grid.
        assert inside == (not _has_justified_objection_on_grid(g, x, 0.25))
        outcomes.add(inside)
    assert outcomes == {True, False}


def test_contains_the_core() -> None:
    rng = Random(1)
    checked = 0
    for _ in range(30):
        g = _zero_normalized_game(4, rng)
        for x in Core(g).vertices():
            assert BargainingSet(g).contains(x)
            checked += 1
    assert checked > 20


def test_equals_the_core_in_convex_games() -> None:
    pytest.importorskip("highspy")
    g = Game(4, {S: float(S.bit_count() ** 2) for S in range(16)})
    points = sample_imputation_set(g, n_samples=200, seed=0)
    inside = [BargainingSet(g).contains(x) for x in points]
    assert inside == [is_in_core(g, x) for x in points]
    assert set(inside) == {True, False}


def test_all_coalitions_are_tried_by_default() -> None:
    pytest.importorskip("highspy")
    rng = Random(0)
    missed = 0
    for _ in range(50):
        g = _zero_normalized_game(6, rng)
        for x in sample_imputation_set(g, n_samples=2, seed=0):
            inside = BargainingSet(g, n_max=6).contains(x)
            assert inside == BargainingSet(g, n_max=6, max_objections_per_pair=64).contains(x)
            missed += inside != BargainingSet(g, n_max=6, max_objections_per_pair=1).contains(x)
    assert missed > 0  # a limit does miss objections


def test_explain_and_witness() -> None:
    g = Game.from_coalitions(n_players=3, values={3: 10, 5: 0, 6: 0, 7: 10})
    bs = BargainingSet(g)
    assert bs.explain([5, 5, 0]) == ["In the bargaining set."]
    assert "not an imputation" in bs.explain([5, 6, 0])[0]
    lines = bs.explain([0, 0, 10], record_counter_attempts=True)
    assert any(line.startswith("Witness objection") for line in lines)
    result = bs.check([0, 0, 10])
    assert result.witness is not None
    w = result.witness
    assert w.coalition == 0b011 and w.j == 2
    assert sum(w.y[:2]) == pytest.approx(10) and min(w.y[:2]) > 0
    for search in ("random", "all"):
        assert not bs.check([0, 0, 10], search=search, seed=1).in_set


def test_sampling_and_grid() -> None:
    g = Game.from_coalitions(n_players=3, values={3: 80, 5: 60, 6: 40, 7: 120})
    bs = BargainingSet(g)
    pts = bs.sample_points(n_samples=5, seed=0)
    assert len(pts) == 5 and all(bs.contains(p) for p in pts)
    assert bs.sample_point(seed=0) is not None
    grid = bs.scan_imputation_grid(step=40)
    assert len(grid) == 10
    assert all(inside == bs.contains(x) for x, inside in grid)

    single = BargainingSet(Game.from_coalitions(n_players=3, values={1: 1, 2: 1, 4: 1, 7: 3}))
    assert single.sample_points(n_samples=3) == [[1.0, 1.0, 1.0]]
    assert single.scan_imputation_grid(step=1) == [([1.0, 1.0, 1.0], True)]
    empty = BargainingSet(Game.from_coalitions(n_players=3, values={1: 1, 2: 1, 4: 1, 7: 2}))
    assert empty.sample_points(n_samples=3) == [] and empty.scan_imputation_grid(step=1) == []


def test_invalid_arguments() -> None:
    bs = BargainingSet(Game.from_coalitions(n_players=3, values={7: 1}))
    with pytest.raises(InvalidParameterError):
        bs.check([1, 0, 0], search="best")
    with pytest.raises(InvalidParameterError):
        bs.sample_points(n_samples=0)
    with pytest.raises(InvalidParameterError):
        bs.scan_imputation_grid(step=0)
    with pytest.raises(NotSupportedError):
        BargainingSet(Game.from_coalitions(n_players=5, values={31: 1})).check([1, 0, 0, 0, 0])
