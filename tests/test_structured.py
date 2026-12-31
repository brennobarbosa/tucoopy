"""Methods that use the structure of the game, compared with the ones that go through all coalitions."""

from __future__ import annotations

import random
from fractions import Fraction as F

import pytest

from tucoopy.base.exceptions import InvalidParameterError
from tucoopy.games import airport_game, bankruptcy_game
from tucoopy.solutions import exact_nucleolus, shapley_value
from tucoopy.structured import (
    Rule,
    airport_nucleolus,
    airport_shapley,
    bankruptcy_nucleolus,
    bankruptcy_shapley,
    rules_game,
    rules_shapley,
    tree_game,
    tree_nucleolus,
    tree_shapley,
)


def amounts(r: random.Random) -> list[int]:
    # Few different values, so that ties and zeros are common.
    return [r.randint(0, r.choice([3, 12])) for _ in range(r.randint(1, 6))]


def test_airport_agrees_with_all_coalitions() -> None:
    r = random.Random(1)
    for _ in range(150):
        costs = amounts(r)
        g = airport_game(costs)
        assert airport_shapley(costs) == pytest.approx([-xi for xi in shapley_value(g)])
        assert airport_nucleolus([F(c) for c in costs]) == [-xi for xi in exact_nucleolus(g).x]


def test_bankruptcy_agrees_with_all_coalitions() -> None:
    r = random.Random(2)
    for _ in range(150):
        claims = amounts(r)
        estate = r.randint(0, sum(claims))
        g = bankruptcy_game(estate, claims)
        assert bankruptcy_shapley(estate, claims) == pytest.approx(shapley_value(g))
        assert bankruptcy_nucleolus(F(estate), [F(c) for c in claims]) == exact_nucleolus(g).x


def test_rules_agree_with_all_coalitions() -> None:
    r = random.Random(3)
    for _ in range(100):
        n = r.randint(1, 6)
        rules = []
        for _ in range(r.randint(0, 6)):
            present = r.sample(range(n), r.randint(1, n))
            others = [i for i in range(n) if i not in present]
            rules.append(Rule(present, r.randint(-5, 9), r.sample(others, r.randint(0, len(others)))))
        assert rules_shapley(n, rules) == pytest.approx(shapley_value(rules_game(n, rules)))


def random_tree(r: random.Random, n_nodes: int) -> list[int | None]:
    """Each node comes after an earlier one or the source, and then the numbers are shuffled."""
    number = r.sample(range(n_nodes), n_nodes)
    parents: list[int | None] = [None] * n_nodes
    for k in range(1, n_nodes):
        before = r.randint(-1, k - 1)
        parents[number[k]] = None if before < 0 else number[before]
    return parents


def test_tree_agrees_with_all_coalitions() -> None:
    r = random.Random(5)
    for _ in range(300):
        costs = [r.randint(0, r.choice([3, 12])) for _ in range(r.randint(1, 7))]
        nodes = range(len(costs))
        parents = random_tree(r, len(costs))
        # Half of the networks have empty nodes and nodes with several players.
        locations = r.choices(nodes, k=r.randint(1, 6)) if r.random() < 0.5 else None
        g = tree_game(parents, costs, locations)
        assert tree_shapley(parents, costs, locations) == pytest.approx([-xi for xi in shapley_value(g)])
        exact = [-xi for xi in exact_nucleolus(g).x]
        assert tree_nucleolus(parents, [F(c) for c in costs], locations) == exact
        assert tree_nucleolus(parents, costs, locations) == pytest.approx([float(xi) for xi in exact])


def test_tree_with_one_line_is_an_airport() -> None:
    r = random.Random(6)
    for _ in range(50):
        steps = [F(r.randint(0, 9)) for _ in range(r.randint(1, 30))]
        costs = [sum(steps[: k + 1], F(0)) for k in range(len(steps))]
        line = [None, *range(len(steps) - 1)]
        assert tree_shapley(line, steps) == airport_shapley(costs)
        assert tree_nucleolus(line, steps) == airport_nucleolus(costs)


def test_tree_cost_of_each_coalition() -> None:
    # source - 0 - 1 (players 0 and 1), and 0 - 2 (player 2). Nobody is at node 0 or uses node 3.
    g = tree_game([None, 0, 0, None], [5, 2, 1, 100], locations=[1, 1, 2])
    assert [g.value(S) for S in range(8)] == [0, -7, -7, -7, -6, -8, -8, -8]


def test_large_games() -> None:
    r = random.Random(4)
    costs = [r.uniform(1, 100) for _ in range(500)]
    assert sum(airport_shapley(costs)) == pytest.approx(max(costs))
    assert sum(airport_nucleolus(costs)) == pytest.approx(max(costs))
    assert sum(bankruptcy_nucleolus(10_000.0, costs)) == pytest.approx(10_000)
    claims = [r.randint(1, 20) for _ in range(40)]
    assert sum(bankruptcy_shapley(150, claims)) == pytest.approx(150)
    parents = random_tree(r, 500)
    assert sum(tree_shapley(parents, costs)) == pytest.approx(sum(costs))
    assert sum(tree_nucleolus(parents, costs)) == pytest.approx(sum(costs))
    links = [Rule([i, j], 1) for i in range(100) for j in range(i)]
    assert rules_shapley(100, links) == pytest.approx([49.5] * 100)


def test_rules_accept_any_iterable_more_than_once() -> None:
    rule = Rule((i for i in (0, 1)), 4)
    assert rules_shapley(2, [rule]) == rules_shapley(2, [rule]) == [2.0, 2.0]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: airport_shapley([]), "at least one"),
        (lambda: airport_nucleolus([1, -1]), "nonnegative"),
        (lambda: airport_shapley([float("nan")]), "finite"),
        (lambda: bankruptcy_nucleolus(7, [1, 2]), "at most the sum"),
        (lambda: bankruptcy_shapley(7, [1, 2]), "at most the sum"),
        (lambda: bankruptcy_shapley(1, [1.5, 2]), "integer"),  # type: ignore[list-item]
        (lambda: rules_shapley(0, []), "n_players"),
        (lambda: rules_shapley(2, [Rule([], 1)]), "at least one player"),
        (lambda: rules_shapley(2, [Rule([0], 1, [0])]), "both present and absent"),
        (lambda: rules_game(2, [Rule([2], 1)]), "between 0 and 1"),
        (lambda: tree_shapley([None], [1, 2]), "length 2"),
        (lambda: tree_nucleolus([None, 5], [1, 2]), "between 0 and 1"),
        (lambda: tree_nucleolus([None, 2, 1], [1, 2, 3]), "without cycles"),
        (lambda: tree_shapley([None], [1], []), "locations"),
    ],
)
def test_invalid_data(call, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidParameterError, match=message):
        call()
