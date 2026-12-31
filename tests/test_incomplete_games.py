"""Games with unknown values: every conclusion is compared with complete games or with a linear program."""

from __future__ import annotations

import random
from math import inf

import pytest

from tucoopy import Game
from tucoopy.base.coalition import all_coalitions, coalition_sums, size, subcoalitions
from tucoopy.base.exceptions import (
    InvalidGameError,
    InvalidParameterError,
    NotSupportedError,
)
from tucoopy.properties import is_convex, is_superadditive
from tucoopy.solutions import shapley_value
from tucoopy.uncertainty import (
    IncompleteGame,
    check_stability,
    has_extension,
    shapley_bounds,
    value_bounds,
)

PAIR = {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100}


def needs_lp() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("highspy")


def random_game(r: random.Random, n: int, kind: str) -> Game:
    """Complete game of the given kind, with integer values."""
    v = [0.0] * (1 << n)
    if kind == "convex":  # a sum of unanimity games with positive weights, plus any additive game
        weights = {T: r.randint(0, 4) if size(T) > 1 else r.randint(-3, 5) for T in range(1, 1 << n)}
        v = [float(sum(w for T, w in weights.items() if T & S == T)) for S in range(1 << n)]
    else:
        for S in range(1, 1 << n):
            parts = [v[A] + v[S & ~A] for A in subcoalitions(S) if 0 < A < S]
            smallest = max([*parts, 0.0]) if "monotonic" in kind else max(parts, default=-3.0)
            v[S] = smallest + r.randint(0, 5)
    return Game(n, dict(enumerate(v)))


def hide(r: random.Random, g: Game, **options) -> IncompleteGame:  # type: ignore[no-untyped-def]
    """Keep the grand coalition and some of the other values."""
    share = r.random()
    known = {S: v for S, v in g.v.items() if g.grand_coalition == S or r.random() < share}
    return IncompleteGame(g.n_players, known, **options)


ASSUMPTIONS = [("superadditive",), ("monotonic",), ("monotonic", "superadditive"), ("convex",)]


@pytest.mark.parametrize("assume", ASSUMPTIONS)
def test_limits_contain_the_hidden_game(assume: tuple[str, ...]) -> None:
    needs_lp()
    r = random.Random(1)
    for _ in range(25):
        full = random_game(r, r.randint(2, 4), "convex" if "convex" in assume else "monotonic superadditive")
        g = hide(r, full, assume=assume)
        assert has_extension(g)
        bounds = value_bounds(g)
        for S in all_coalitions(g.n_players):
            assert bounds.lower[S] - 1e-6 <= full.value(S) <= bounds.upper[S] + 1e-6
        for (low, high), xi in zip(shapley_bounds(g), shapley_value(full), strict=True):
            assert low - 1e-6 <= xi <= high + 1e-6


@pytest.mark.parametrize("assume", ASSUMPTIONS[:3])
def test_limits_without_a_program_agree_with_the_program(assume: tuple[str, ...]) -> None:
    needs_lp()
    from tucoopy.uncertainty._extensions import ExtensionProgram

    r = random.Random(2)
    contradictions = 0
    for _ in range(60):
        n = r.randint(2, 4)
        g = hide(r, random_game(r, n, "superadditive"), assume=assume)
        if r.random() < 0.5:
            g = g.reveal(r.randrange(1, 1 << n), r.randint(-4, 12))
        program = ExtensionProgram(n, g.known, assume, 1e-9)
        assert has_extension(g) == program.is_feasible()
        if not has_extension(g):
            contradictions += 1
            continue
        bounds = value_bounds(g)
        for S in all_coalitions(n):
            assert (bounds.lower[S], bounds.upper[S]) == pytest.approx(program.limits({S: 1.0}), abs=1e-6)
    assert 0 < contradictions < 60


def test_nothing_is_left_to_find_when_all_values_are_known() -> None:
    needs_lp()
    full = random_game(random.Random(3), 4, "convex")
    for assume in ("monotonic", "superadditive", "convex"):
        g = IncompleteGame(4, {S: v + 10 * size(S) for S, v in full.v.items()}, assume)  # type: ignore[arg-type]
        assert g.unknown == []
        bounds = value_bounds(g)
        assert bounds.lower == bounds.upper == list(g.known.values())
        shapley = shapley_value(bounds.lower_game())
        assert shapley_bounds(g) == [(pytest.approx(xi), pytest.approx(xi)) for xi in shapley]


def in_core(g: Game, x: list[float]) -> bool:
    return all(r >= v - 1e-6 for r, v in zip(coalition_sums(x, n_players=g.n_players), g.v.values(), strict=True))


@pytest.mark.parametrize("assume", ["superadditive", "convex"])
def test_stability_in_complete_games(assume: str) -> None:
    if assume == "convex":
        needs_lp()
    r = random.Random(4)
    answers = set()
    for _ in range(60):
        full = random_game(r, 3, assume)
        g = hide(r, full, assume=assume)
        total = full.value(7)
        a, b = sorted(r.uniform(0, max(total, 0)) for _ in range(2))
        x = [a, b - a, total - b]
        check = check_stability(g, x)
        answers.add(check.stable)
        if check.stable == "always":
            assert in_core(full, x)
        if check.stable == "never":
            assert not in_core(full, x)
        if check.stable == "sometimes" and assume == "superadditive":
            # Some extension reaches the largest value of the first doubtful coalition.
            S = check.coalitions[0]
            high = value_bounds(g).upper[S]
            if high < inf:
                assert check_stability(g.reveal(S, high), x).stable == "never"
    assert answers == {"always", "sometimes", "never"}


def test_convex_extension_with_no_room_to_spare() -> None:
    needs_lp()
    # Some convex extension fits below x, but touches it in many coalitions. HiGHS used to miss it, by rounding.
    known = {0b0011: 2, 0b0101: 3, 0b0110: 1, 0b0111: 3, 0b1000: -1, 0b1010: 1, 0b1111: 18}
    g = IncompleteGame(4, known, "convex")
    for shift in (0, 1e-9, 1e-7, -1e-7):
        x = [2 + shift, 0, 15 - shift, 1]
        assert check_stability(g, x, tol=1e-6).stable == "sometimes"


def test_lower_and_upper_games() -> None:
    bounds = value_bounds(IncompleteGame(3, PAIR, player_labels=["Ana", "Bia", "Caio"]))
    assert bounds.lower == [0, 0, 0, 60, 0, 0, 0, 100]
    assert bounds.upper == [0, 0, 0, 60, 0, 100, 100, 100]
    assert is_superadditive(bounds.lower_game())
    assert bounds.upper_game().player_labels == ["Ana", "Bia", "Caio"]
    assert not is_convex(bounds.upper_game())


def test_values_without_limit() -> None:
    # Nothing is known about player 2 alone, so the pair 01 has no upper limit either.
    g = IncompleteGame(3, {(0, 1, 2): 10})
    bounds = value_bounds(g)
    assert bounds.lower[1] == -inf
    assert bounds.upper[1] == inf
    with pytest.raises(InvalidGameError, match="no upper limit"):
        bounds.upper_game()
    with pytest.raises(InvalidGameError, match="no lower limit"):
        bounds.lower_game()
    assert check_stability(g, [5, 5, 0]).stable == "sometimes"


def test_shapley_without_limit() -> None:
    needs_lp()
    assert shapley_bounds(IncompleteGame(2, {(0, 1): 10})) == [(-inf, inf), (-inf, inf)]
    assert shapley_bounds(IncompleteGame(2, {(0, 1): 10}, "monotonic")) == [(pytest.approx(0), pytest.approx(10))] * 2


def test_reveal_keeps_the_original() -> None:
    g = IncompleteGame(3, PAIR, ["monotonic", "superadditive"])
    h = g.reveal([0, 2], 40)
    assert (g.unknown, h.unknown) == ([5, 6], [6])
    assert h.assume == g.assume == {"monotonic", "superadditive"}


def test_invalid_data() -> None:
    contradiction = IncompleteGame(2, {(0,): 6, (1,): 6, (0, 1): 10})
    assert not has_extension(contradiction)
    with pytest.raises(InvalidGameError, match="no game has"):
        value_bounds(contradiction)
    with pytest.raises(InvalidParameterError, match="assume"):
        IncompleteGame(2, {}, "fair")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError, match="assume"):
        IncompleteGame(2, {}, [])
    with pytest.raises(InvalidGameError, match="out of range"):
        IncompleteGame(2, {(2,): 1})
    with pytest.raises(InvalidParameterError, match="grand coalition"):
        check_stability(IncompleteGame(2, {(0,): 1}), [1, 1])
    with pytest.raises(InvalidParameterError, match="one entry per player"):
        check_stability(IncompleteGame(2, {(0, 1): 2}), [1, 1, 0])
    with pytest.raises(NotSupportedError):
        value_bounds(IncompleteGame(9, {}))
    assert check_stability(IncompleteGame(2, {(0, 1): 2}), [1, 2]).stable == "never"
