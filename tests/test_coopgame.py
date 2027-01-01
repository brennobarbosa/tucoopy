"""
Comparison with coopgame, an independent library written in Rust.

https://github.com/matsu7874/coopgame (Python package `coopgame-py`)
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import pytest

coopgame = pytest.importorskip("coopgame", reason="needs coopgame-py")
pytest.importorskip("highspy")

from tucoopy import Game  # noqa: E402
from tucoopy import power, solutions  # noqa: E402
from tucoopy.base.exceptions import TucoopyError  # noqa: E402
from tucoopy.geometry import least_core_epsilon_star  # noqa: E402


def _games(kind: str, count: int, seed: int) -> list[Game]:
    r = random.Random(seed)
    games = []
    for k in range(count):
        n = 2 + k % 4
        if kind == "integer":
            v = {S: float(r.randint(0, 5) * S.bit_count()) for S in range(1 << n)}
        elif kind == "negative":
            v = {S: float(r.randint(-4, 6)) for S in range(1 << n)}
        else:
            v = {S: round((1 + r.random()) * S.bit_count() ** 2, 3) for S in range(1 << n)}
        v[0] = 0.0
        N = (1 << n) - 1
        v[N] = max(v[N], sum(v[1 << i] for i in range(n)))
        games.append(Game(n_players=n, v=v))
    return games


GAMES = [g for i, kind in enumerate(("integer", "negative", "decimal")) for g in _games(kind, 24, i)]


def _other(g: Game) -> Any:
    return coopgame.Game([g.value(S) for S in range(1, g.grand_coalition + 1)])


PAIRS: dict[str, tuple[Callable[[Game], Any], Callable[[Any], Any]]] = {
    "shapley": (solutions.shapley_value, coopgame.shapley),
    "banzhaf": (solutions.banzhaf_value, coopgame.banzhaf),
    "solidarity": (power.solidarity_value, coopgame.solidarity),
    "nucleolus": (lambda g: solutions.nucleolus(g).x, lambda h: coopgame.nucleolus(h)["allocation"]),
    "prenucleolus": (lambda g: solutions.prenucleolus(g).x, lambda h: coopgame.prenucleolus(h)["allocation"]),
    "per capita nucleolus": (
        lambda g: solutions.per_capita_nucleolus(g).x,
        lambda h: coopgame.per_capita_nucleolus(h)["allocation"],
    ),
    "per capita prenucleolus": (
        lambda g: solutions.per_capita_prenucleolus(g).x,
        lambda h: coopgame.per_capita_nucleolus(h, "preimputation")["allocation"],
    ),
    "modiclus": (lambda g: solutions.modiclus(g).x, lambda h: coopgame.modiclus(h)["allocation"]),
    "least core": (
        lambda g: [least_core_epsilon_star(g)],
        lambda h: [coopgame.least_core(h, "preimputation")["epsilon"]],
    ),
    "myerson": (
        lambda g: solutions.myerson_value(g, edges=[(i, i + 1) for i in range(g.n_players - 1)]).x,
        lambda h: coopgame.myerson(h, [(i, i + 1) for i in range(h.players - 1)]),
    ),
    "owen": (
        lambda g: solutions.owen_value(g, unions=[[0, 1], *([i] for i in range(2, g.n_players))]).x,
        lambda h: coopgame.owen(h, [[0, 1], *([i] for i in range(2, h.players))]),
    ),
}


@pytest.mark.parametrize("name", PAIRS)
def test_same_result(name: str) -> None:
    ours, theirs = PAIRS[name]
    for g in GAMES:
        if name == "modiclus" and g.n_players > 4:
            continue
        assert list(ours(g)) == pytest.approx(list(theirs(_other(g))), abs=2e-5), g.v


@pytest.mark.parametrize(
    ("ours", "theirs", "at_least"),
    [
        (solutions.tau_value, coopgame.tau_value, 10),
        (lambda g: solutions.gately_point(g).x, coopgame.gately_point, 10),
        (
            lambda g: solutions.proportional_nucleolus(g).x,
            lambda h: coopgame.proportional_nucleolus(h)["allocation"],
            20,
        ),
        (
            lambda g: solutions.disruption_nucleolus(g).x,
            lambda h: coopgame.disruption_nucleolus(h)["allocation"],
            5,
        ),
    ],
    ids=["tau", "gately", "proportional nucleolus", "disruption nucleolus"],
)
def test_same_result_where_both_are_defined(ours: Any, theirs: Any, at_least: int) -> None:
    compared = 0
    for g in GAMES:
        try:
            x, y = ours(g), theirs(_other(g))
        except (TucoopyError, ValueError):
            continue
        if x is None or y is None:
            continue
        compared += 1
        assert list(x) == pytest.approx(list(y), abs=2e-5), g.v
    assert compared >= at_least


def test_same_fractions() -> None:
    for g in GAMES:
        values = [solutions.exact.to_fraction(g.value(S)) for S in range(1, g.grand_coalition + 1)]
        assert solutions.exact_nucleolus(g).x == coopgame.nucleolus_exact(values)["allocation"]
        assert solutions.exact_prenucleolus(g).x == coopgame.nucleolus_exact(values, "preimputation")["allocation"]


def test_same_power_indices() -> None:
    r = random.Random(9)
    for _ in range(30):
        weights = [r.randint(1, 9) for _ in range(5)]
        quota = sum(weights) // 2 + 1
        g = Game.from_value_function(
            n_players=5, value_fn=lambda S: float(sum(weights[i] for i in S) >= quota)
        )
        theirs = coopgame.power_indices(_other(g))
        assert power.johnston_index(g) == pytest.approx(theirs["johnston"])
        assert power.deegan_packel_index(g) == pytest.approx(theirs["deegan_packel"])
        assert power.holler_index(g) == pytest.approx(theirs["public_good"])
        assert power.coleman_prevent_index(g) == pytest.approx(theirs["coleman_prevent"])
        assert power.coleman_initiate_index(g) == pytest.approx(theirs["coleman_initiative"])
        assert power.coleman_collectivity_power_to_act(g) == pytest.approx(theirs["coleman_collectivity"])
