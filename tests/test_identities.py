"""Generators, transforms and simple values, checked against brute force and known identities."""

from __future__ import annotations

from itertools import combinations, permutations
from random import Random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import InvalidCoalitionError, InvalidGameError, InvalidParameterError
from tucoopy.games import (
    additive_game,
    assignment_game,
    cost_sharing_game,
    market_game,
    mst_game,
    production_game,
    savings_game,
)
from tucoopy.power.koenig_brauninger import koenig_brauninger_index
from tucoopy.properties.convexity import is_concave, is_convex
from tucoopy.properties.cost_games import is_cost_game, validate_cost_game
from tucoopy.solutions import (
    cis_value,
    ensc_value,
    esd_value,
    proportional_value,
    shapley_value,
)
from tucoopy.transforms import (
    add_games,
    affine_game,
    dual_game,
    harsanyi_dividends,
    inverse_mobius_transform,
    mobius_transform,
    restrict_to_players,
    scale_game,
    shift_game,
    sub_games,
    subgame,
)


def _random_game(n: int, rng: Random, labels: bool = False) -> Game:
    v = {S: rng.uniform(-3, 10) for S in range(1 << n)}
    return Game(n, {**v, 0: 0.0}, [f"P{i}" for i in range(n)] if labels else None)


GAMES = [_random_game(n, Random(seed)) for seed, n in enumerate([1, 2, 3, 4, 5])]


# --- values -----------------------------------------------------------------------------


@pytest.mark.parametrize("g", GAMES, ids=lambda g: f"n={g.n_players}")
def test_cis_ensc_and_esd(g: Game) -> None:
    vN = g.value(g.grand_coalition)
    for value in (cis_value, ensc_value, esd_value):
        assert sum(value(g)) == pytest.approx(vN)
    assert esd_value(g) == pytest.approx(cis_value(g))
    assert ensc_value(g) == pytest.approx(cis_value(dual_game(g)))


@pytest.mark.parametrize("value", [cis_value, ensc_value, shapley_value, proportional_value])
def test_values_give_each_player_their_worth_in_additive_games(value) -> None:
    assert value(additive_game([1.0, 2.0, 5.0])) == pytest.approx([1.0, 2.0, 5.0])


def test_ensc_known_result() -> None:
    g = Game.from_coalitions(n_players=3, values={3: 80, 5: 60, 6: 40, 7: 120})
    # Separable contributions 80, 60 and 40; the missing -60 is split equally.
    assert ensc_value(g) == pytest.approx([60, 40, 20])


def test_proportional_value_is_undefined_without_proportions() -> None:
    with pytest.raises(InvalidGameError):
        proportional_value(Game.from_coalitions(n_players=2, values={3: 1}))
    with pytest.raises(InvalidGameError):
        proportional_value(Game.from_coalitions(n_players=2, values={1: 1, 2: -1, 3: 1}))
    assert proportional_value(Game.from_coalitions(n_players=2, values={3: 0})) == [0.0, 0.0]


# --- generators -------------------------------------------------------------------------


def _mst_cost_by_enumeration(nodes: list[int], w: list[list[float]]) -> float:
    edges = list(combinations(nodes, 2))
    best = float("inf") if len(nodes) > 1 else 0.0
    for tree in combinations(edges, len(nodes) - 1):
        group = {i: i for i in nodes}
        for i, j in tree:
            a, b = group[i], group[j]
            group = {k: (a if c == b else c) for k, c in group.items()}
        if len(set(group.values())) == 1:
            best = min(best, sum(w[i][j] for i, j in tree))
    return best


def test_mst_game_matches_the_enumeration_of_all_spanning_trees() -> None:
    rng = Random(0)
    for _ in range(5):
        n = 5
        w = [[0.0] * n for _ in range(n)]
        for i, j in combinations(range(n), 2):
            w[i][j] = w[j][i] = float(rng.randint(1, 9))
        g = mst_game(w)
        for S in range(1, 1 << n):
            nodes = [i for i in range(n) if S >> i & 1]
            assert g.value(S) == pytest.approx(-_mst_cost_by_enumeration(nodes, w))


@pytest.mark.parametrize(
    "weights",
    [
        [[0, 1], [5, 0]],
        [[0, 1], [1]],
        [[0, float("inf")], [float("inf"), 0]],
        [[0, float("nan")], [float("nan"), 0]],
    ],
    ids=["asymmetric", "ragged", "disconnected", "nan"],
)
def test_mst_game_rejects_bad_weights(weights) -> None:
    with pytest.raises(InvalidParameterError):
        mst_game(weights)


def test_market_game_is_the_assignment_game_of_the_trade_surplus() -> None:
    pytest.importorskip("highspy")
    rng = Random(3)
    for _ in range(10):
        buyers = [rng.randint(1, 10) for _ in range(rng.randint(1, 3))]
        sellers = [rng.randint(1, 10) for _ in range(rng.randint(1, 3))]
        g = market_game(buyers, sellers)
        h = assignment_game([[max(0, b - s) for s in sellers] for b in buyers])
        assert g.v == pytest.approx(h.v)


def test_cost_and_savings_games() -> None:
    costs = [0, 4, 5, 7, 6, 8, 9, 11]
    g = cost_sharing_game([4, 5, 6], costs, player_labels=["a", "b", "c"])
    assert g.v == {0: 0, 1: 0, 2: 0, 3: 2, 4: 0, 5: 2, 6: 2, 7: 4}
    assert g.v == savings_game([4, 5, 6], costs).v
    assert g.player_labels == ["a", "b", "c"]
    with pytest.raises(InvalidParameterError):
        cost_sharing_game([4, 5, 6], costs[:-1])


def test_production_game_is_additive() -> None:
    g = production_game([[1, 2], [3, 0], [0, 4]], [10, 5])
    assert g.v == pytest.approx(additive_game([20, 30, 20]).v)
    for resources in ([[1], [1, 2]], [[1, 2, 3], [1, 2, 3]]):
        with pytest.raises(InvalidParameterError):
            production_game(resources, [10, 5])


# --- transforms -------------------------------------------------------------------------


def test_linear_operations_on_games() -> None:
    rng = Random(4)
    g, h = _random_game(4, rng, labels=True), _random_game(4, rng)
    total = add_games(g, h)
    assert shapley_value(total) == pytest.approx(
        [a + b for a, b in zip(shapley_value(g), shapley_value(h))]
    )
    assert sub_games(total, h).v == pytest.approx(g.v)
    assert affine_game(g, 2.0, 3.0).v == shift_game(scale_game(g, 2.0), 3.0).v
    assert shift_game(g, 3.0).value(0) == 0.0
    for k in (total, add_games(h, g), scale_game(g, 2), shift_game(g, 1), dual_game(g)):
        assert k.player_labels == g.player_labels
    for op in (add_games, sub_games):
        with pytest.raises(InvalidParameterError):
            op(g, _random_game(3, rng))


@pytest.mark.parametrize("g", GAMES, ids=lambda g: f"n={g.n_players}")
def test_dual_game(g: Game) -> None:
    assert dual_game(dual_game(g)).v == pytest.approx(g.v)
    assert shapley_value(dual_game(g)) == pytest.approx(shapley_value(g))


def test_subgame_renumbers_players_in_order() -> None:
    g = _random_game(4, Random(5), labels=True)
    h = subgame(g, 0b1010)
    assert h.v == {0: 0.0, 1: g.value(0b0010), 2: g.value(0b1000), 3: g.value(0b1010)}
    assert h.player_labels == ["P1", "P3"]
    assert restrict_to_players(g, [3, 1]).v == h.v
    for bad in (0, 16, -1):
        with pytest.raises(InvalidCoalitionError):
            subgame(g, bad)


@pytest.mark.parametrize("backend", ["python", "numpy", "auto"])
def test_mobius_transform_matches_the_definition(backend: str) -> None:
    if backend == "numpy":
        pytest.importorskip("numpy")
    f = [_random_game(4, Random(6)).value(S) for S in range(16)]
    expected = [
        sum((-1) ** (S ^ T).bit_count() * f[T] for T in range(16) if T & S == T) for S in range(16)
    ]
    d = mobius_transform(f, backend=backend)
    assert d == pytest.approx(expected)
    assert inverse_mobius_transform(d, backend=backend) == pytest.approx(f)


def test_mobius_transform_rejects_bad_input() -> None:
    for f in (mobius_transform, inverse_mobius_transform):
        with pytest.raises(InvalidParameterError):
            f([0.0, 1.0, 2.0])
        with pytest.raises(InvalidParameterError):
            f([0.0, 1.0], n_players=2)
        with pytest.raises(InvalidParameterError):
            f([0.0, 1.0], backend="fortran")


def test_shapley_value_splits_harsanyi_dividends_equally() -> None:
    g = _random_game(4, Random(7))
    phi = [0.0] * 4
    for S, d in harsanyi_dividends(g).items():
        for i in range(4):
            if S >> i & 1:
                phi[i] += d / S.bit_count()
    assert phi == pytest.approx(shapley_value(g))


# --- properties -------------------------------------------------------------------------


def test_convexity_matches_the_definition() -> None:
    rng = Random(8)
    seen = set()
    for _ in range(300):
        v = {S: float(rng.randint(0, 1 + S.bit_count() ** 2 // 2)) for S in range(8)}
        g = Game(3, {**v, 0: 0.0})
        gaps = [
            g.value(S | T) + g.value(S & T) - g.value(S) - g.value(T)
            for S in range(8)
            for T in range(8)
        ]
        assert is_convex(g) == (min(gaps) >= 0)
        assert is_concave(g) == (max(gaps) <= 0)
        assert is_concave(g) == is_convex(dual_game(g))
        seen.add((is_convex(g), is_concave(g)))
    assert {(True, False), (False, True), (False, False)} <= seen


def test_cost_game_recognizer() -> None:
    assert is_cost_game(mst_game([[0, 1, 2], [1, 0, 2], [2, 2, 0]]))
    assert not is_cost_game(additive_game([1, 2]))
    decreasing_cost = Game.from_coalitions(n_players=2, values={1: -2, 2: -2, 3: -1})
    assert not is_cost_game(decreasing_cost)
    with pytest.raises(InvalidGameError):
        validate_cost_game(decreasing_cost)


def test_koenig_brauninger_index() -> None:
    # Player 0 has a veto; the winning coalitions are {0,1}, {0,2} and {0,1,2}.
    g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 1, 4: 0, 5: 1, 6: 0, 7: 1})
    assert koenig_brauninger_index(g) == pytest.approx([1.0, 2 / 3, 2 / 3])


def test_shapley_value_is_the_mean_of_the_marginal_vectors() -> None:
    g = _random_game(4, Random(9))
    total = [0.0] * 4
    for order in permutations(range(4)):
        S = 0
        for i in order:
            total[i] += g.value(S | 1 << i) - g.value(S)
            S |= 1 << i
    assert shapley_value(g) == pytest.approx([t / 24 for t in total])
