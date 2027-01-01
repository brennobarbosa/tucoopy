"""Exact nucleolus, Kohlberg's criterion and the variants of the nucleolus."""

from __future__ import annotations

import random
from fractions import Fraction as F

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import InvalidGameError, InvalidParameterError, NotSupportedError
from tucoopy.games import bankruptcy_game
from tucoopy.solutions import (
    disruption_nucleolus,
    exact_nucleolus,
    exact_prenucleolus,
    nucleolus,
    per_capita_nucleolus,
    per_capita_prenucleolus,
    prenucleolus,
    proportional_nucleolus,
    verify_nucleolus,
    verify_prenucleolus,
)

PIPELINE = Game.from_coalitions(n_players=3, values={3: 60, 5: 40, 6: 20, 7: 100})


def random_games(count: int, seed: int, sizes: tuple[int, ...] = (2, 3, 4, 5)) -> list[Game]:
    r = random.Random(seed)
    makers = [
        lambda s: float(r.randint(0, 4) * s),
        lambda s: round(r.random() * s**1.5, 3),
        lambda s: float(r.randint(-3, 6)),
        lambda s: float(r.random() < 0.5) if s > 1 else 0.0,
    ]
    games = []
    for k in range(count):
        n = r.choice(sizes)
        v = {S: makers[k % 4](S.bit_count()) if S else 0.0 for S in range(1 << n)}
        v[(1 << n) - 1] = max(v[(1 << n) - 1], round(sum(v[1 << i] for i in range(n)), 6))
        games.append(Game(n_players=n, v=v))
    return games


def excess(g: Game, S: int, x: list) -> F:
    return F(repr(float(g.value(S)))) - sum(F(xi) for i, xi in enumerate(x) if S >> i & 1)


def test_talmud_in_fractions() -> None:
    claims = [100, 200, 300]
    assert exact_nucleolus(bankruptcy_game(100, claims)).x == [F(100, 3)] * 3
    assert exact_nucleolus(bankruptcy_game(200, claims)).x == [50, 75, 75]
    assert exact_nucleolus(bankruptcy_game(300, claims)).x == [50, 100, 150]


def test_levels_worked_out_by_hand() -> None:
    res = exact_nucleolus(PIPELINE)
    assert res.x == [50, 30, 20]
    assert res.levels == [-20, -30]


def test_decimal_values_are_read_as_written() -> None:
    g = Game.from_coalitions(n_players=2, values={1: 0.1, 2: 0.2, 3: 0.6})
    assert exact_nucleolus(g).x == [F(1, 4), F(7, 20)]


def test_values_can_be_fractions() -> None:
    class Thirds:
        n_players = 3
        grand_coalition = 7

        def value(self, mask: int) -> F:
            return F(mask.bit_count() ** 2, 3)

    assert exact_nucleolus(Thirds()).x == [1, 1, 1]  # type: ignore[arg-type]


def test_one_player_empty_imputation_set_and_limit() -> None:
    assert exact_nucleolus(Game(n_players=1, v={0: 0, 1: 5})).x == [5]
    assert bool(verify_nucleolus(Game(n_players=1, v={0: 0, 1: 5}), [5]))
    g = Game.from_coalitions(n_players=2, values={1: 2, 2: 2, 3: 3})
    with pytest.raises(InvalidGameError, match="imputation set is empty"):
        exact_nucleolus(g)
    assert exact_prenucleolus(g).x == [F(3, 2), F(3, 2)]
    with pytest.raises(NotSupportedError, match="max_players"):
        exact_nucleolus(PIPELINE, max_players=2)


@pytest.mark.parametrize("individual", [True, False])
def test_exact_results_satisfy_the_criterion_and_others_do_not(individual: bool) -> None:
    solve = exact_nucleolus if individual else exact_prenucleolus
    verify = verify_nucleolus if individual else verify_prenucleolus
    for g in random_games(80, seed=11):
        x = solve(g).x
        assert sum(x) == F(repr(float(g.value(g.grand_coalition))))
        assert verify(g, x, tol=0), (g.v, x)
        moved = [x[0] + F(1, 7), *x[1:]]
        moved[-1] -= F(1, 7)
        assert not verify(g, moved, tol=0), (g.v, x)


def test_direction_reduces_the_excesses_it_promises() -> None:
    r = random.Random(4)
    tried = 0
    for g in random_games(80, seed=5):
        n, N = g.n_players, g.grand_coalition
        x = exact_prenucleolus(g).x
        x = [xi + F(r.randint(-3, 3)) for xi in x]
        x[0] += F(repr(float(g.value(N)))) - sum(x)
        check = verify_prenucleolus(g, x, tol=0)
        if check:
            continue
        tried += 1
        assert check.coalitions and check.direction and check.level is not None
        assert abs(sum(check.direction)) < 1e-12
        step = F(1, 10**6)
        y = [xi + step * F(d).limit_denominator(10**6) for xi, d in zip(x, check.direction)]
        for S in range(1, N):
            before, after = excess(g, S, x), excess(g, S, y)
            if S in check.coalitions:
                assert after < before
            elif before >= F(check.level):
                assert abs(after - before) < F(1, 10**9)
        assert len(check.direction) == n
    assert tried > 50


def test_verification_explains_invalid_allocations() -> None:
    assert "not efficient" in verify_nucleolus(PIPELINE, [50, 30, 10]).reason
    assert "player 2" in verify_nucleolus(PIPELINE, [80, 30, -10]).reason
    assert "not individually rational" not in verify_prenucleolus(PIPELINE, [80, 30, -10]).reason
    with pytest.raises(InvalidParameterError):
        verify_nucleolus(PIPELINE, [50, 50])
    with pytest.raises(InvalidParameterError):
        verify_nucleolus(PIPELINE, [50, 30, 20], tol=-1)
    with pytest.raises(InvalidParameterError, match="decrease"):
        verify_nucleolus(PIPELINE, [50, 30, 20], excess=lambda S, xS, g: xS)


def test_rounded_allocations_need_a_tolerance() -> None:
    g = bankruptcy_game(100, [100, 200, 300])
    assert not verify_nucleolus(g, [33.33, 33.33, 33.34], tol=1e-6)
    assert verify_nucleolus(g, [33.33, 33.33, 33.34], tol=0.05)


def test_floating_point_agrees_with_fractions() -> None:
    pytest.importorskip("highspy")
    for g in random_games(60, seed=21):
        for approximate, exact in ((nucleolus, exact_nucleolus), (prenucleolus, exact_prenucleolus)):
            assert approximate(g).x == pytest.approx([float(xi) for xi in exact(g).x], abs=1e-7)


def test_variants_satisfy_the_criterion() -> None:
    pytest.importorskip("highspy")

    def per_capita(S: int, xS: float, g: Game) -> float:
        return (g.value(S) - xS) / S.bit_count()

    def proportional(S: int, xS: float, g: Game) -> float:
        return (g.value(S) - xS) / g.value(S)

    for g in random_games(40, seed=8):
        assert verify_nucleolus(g, per_capita_nucleolus(g).x, excess=per_capita)
        assert verify_prenucleolus(g, per_capita_prenucleolus(g).x, excess=per_capita)
        if all(g.value(S) > 0 for S in range(1, g.grand_coalition + 1)):
            assert verify_nucleolus(g, proportional_nucleolus(g).x, excess=proportional)


def test_per_capita_prenucleolus_shares_changes_of_the_total_equally() -> None:
    pytest.importorskip("highspy")
    more = Game(n_players=3, v={**PIPELINE.v, 7: 130})
    before, after = per_capita_prenucleolus(PIPELINE).x, per_capita_prenucleolus(more).x
    assert [b - a for a, b in zip(before, after)] == pytest.approx([10, 10, 10])


def test_disruption_nucleolus_minimizes_the_largest_disruption() -> None:
    pytest.importorskip("highspy")
    x = disruption_nucleolus(PIPELINE).x

    def largest(y: list[float]) -> float:
        def d(S: int) -> float:
            xS = sum(yi for i, yi in enumerate(y) if S >> i & 1)
            return (100 - xS - PIPELINE.value(7 ^ S)) / (xS - PIPELINE.value(S))

        return max(d(S) for S in range(1, 7))

    r = random.Random(0)
    for _ in range(200):
        a, b = r.uniform(-3, 3), r.uniform(-3, 3)
        assert largest(x) <= largest([x[0] + a, x[1] + b, x[2] - a - b]) + 1e-9
    with pytest.raises(InvalidGameError, match="requires"):
        disruption_nucleolus(Game.from_coalitions(n_players=2, values={1: 1, 2: 1, 3: 2}))


def test_proportional_nucleolus_rejects_negative_worth() -> None:
    with pytest.raises(InvalidGameError, match="v\\(S\\) >= 0"):
        proportional_nucleolus(Game.from_coalitions(n_players=2, values={1: -1, 2: 1, 3: 2}))
