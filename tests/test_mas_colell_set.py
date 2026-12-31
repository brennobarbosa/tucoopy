"""Mas-Colell bargaining set: a literal search for objections, and inclusions known from the theory."""

from __future__ import annotations

from itertools import product
from random import Random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import NotSupportedError
from tucoopy.geometry import BargainingSet, Core, MasColellBargainingSet, prekernel
from tucoopy.geometry._objections import excesses

MAJORITY = Game.from_coalitions(n_players=3, values={3: 60, 5: 60, 6: 60, 7: 60})


def _random_game(n: int, rng: Random) -> Game:
    v = {S: float(rng.randint(0, 10)) if S.bit_count() > 1 else 0.0 for S in range(1 << n)}
    v[(1 << n) - 1] = float(rng.randint(8, 14))
    return Game(n, v)


def _superadditive_cover(g: Game) -> Game:
    v = [g.value(S) for S in range(1 << g.n_players)]
    for S in range(1, len(v)):
        T = (S - 1) & S
        while T:
            v[S] = max(v[S], v[T] + v[S ^ T])
            T = (T - 1) & S
    return Game(g.n_players, dict(enumerate(v)))


def _random_split(g: Game, rng: Random) -> list[float]:
    total = int(g.value(g.grand_coalition))
    cuts = sorted(rng.randint(0, total) for _ in range(g.n_players - 1))
    return [float(b - a) for a, b in zip([0, *cuts], [*cuts, total])]


def _is_answered(g: Game, x: list[float], P: int, y: list[float], tol: float = 0.0) -> bool:
    """Whether some coalition can counter (P, y), as in the definition."""
    n = g.n_players
    return any(
        g.value(Q) > sum(y[k] if P >> k & 1 else x[k] for k in range(n) if Q >> k & 1) + tol
        for Q in range(1, 1 << n)
    )


def _has_unanswered_objection_on_grid(g: Game, x: list[float], steps: int) -> bool:
    """Search a grid of objections, following the definition literally."""
    n = g.n_players
    for P in range(1, 1 << n):
        members = [k for k in range(n) if P >> k & 1]
        units = round((g.value(P) - sum(x[k] for k in members)) * steps)
        if units <= 0:
            continue
        for extra in product(range(units + 1), repeat=len(members)):
            if sum(extra) == units:
                y = x[:]
                for k, e in zip(members, extra):
                    y[k] += e / steps
                if not _is_answered(g, x, P, y):
                    return True
    return False


@pytest.mark.parametrize("n, games, steps", [(3, 60, 4), (4, 25, 2)])
def test_agrees_with_a_literal_search_for_objections(n: int, games: int, steps: int) -> None:
    pytest.importorskip("highspy")
    rng = Random(0)
    outcomes = set()
    for _ in range(games):
        g = _random_game(n, rng)
        x = _random_split(g, rng)
        inside = MasColellBargainingSet(g).contains(x)
        # Data are integers, so an objection without an answer, if any, exists on a fine enough grid.
        assert inside == (not _has_unanswered_objection_on_grid(g, x, steps))
        outcomes.add(inside)
    assert outcomes == {True, False}


def test_witness_is_an_objection_without_an_answer() -> None:
    pytest.importorskip("highspy")
    rng = Random(1)
    sizes = set()
    for _ in range(60):
        g = _random_game(5, rng)
        x = _random_split(g, rng)
        w = MasColellBargainingSet(g).check(x).witness
        if w is None:
            continue
        members = [k for k in range(5) if w.coalition >> k & 1]
        assert sum(w.y) == pytest.approx(g.value(w.coalition))
        assert all(w.y[k] >= x[k] - 1e-7 for k in members)
        assert sum(w.y) > sum(x[k] for k in members)
        assert not _is_answered(g, x, w.coalition, w.y, tol=1e-6)
        sizes.add(len(members))
    assert len(sizes) > 1


def test_contains_the_core_and_the_prekernel() -> None:
    pytest.importorskip("highspy")
    rng = Random(2)
    vertices = 0
    for _ in range(20):
        g = _random_game(4, rng)
        mb = MasColellBargainingSet(g, tol=1e-6)
        assert mb.contains(prekernel(g).x)
        for x in Core(g).vertices():
            assert mb.contains(x)
            vertices += 1
    assert vertices > 20


def test_contains_the_davis_maschler_set_in_superadditive_games() -> None:
    pytest.importorskip("highspy")
    rng = Random(3)
    seen = set()
    for _ in range(150):
        g = _superadditive_cover(_random_game(4, rng))
        x = _random_split(g, rng)
        seen.add((BargainingSet(g).contains(x), MasColellBargainingSet(g).contains(x)))
    assert seen == {(False, False), (False, True), (True, True)}


def test_majority_game_of_the_documentation() -> None:
    mb = MasColellBargainingSet(MAJORITY)
    grid = [(a, b, 60 - a - b) for a in range(0, 61, 5) for b in range(0, 61 - a, 5)]
    assert all(mb.contains(x) == (max(x) < 30) for x in grid)


def test_allocations_that_are_not_efficient_are_outside() -> None:
    result = MasColellBargainingSet(MAJORITY).check([20, 20, 10])
    assert not result.in_set and result.witness is None


def test_player_limit() -> None:
    g = Game.from_coalitions(n_players=4, values={15: 1})
    with pytest.raises(NotSupportedError):
        MasColellBargainingSet(g, n_max=3).check([1, 0, 0, 0])


def test_excesses_follow_the_order_of_the_masks() -> None:
    assert excesses(MAJORITY, [10, 20, 30]) == [0, -10, -20, 30, -30, 20, 10, 0]
