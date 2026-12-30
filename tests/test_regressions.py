"""Regression tests with reference values from the literature or worked out by hand."""

from __future__ import annotations

import itertools
import random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import (
    InvalidGameError,
    InvalidParameterError,
    MissingOptionalDependencyError,
)
from tucoopy.games import OwnedEdge, assignment_game, flow_game, unanimity_game, weighted_voting_game
from tucoopy.power import egalitarian_shapley_value, solidarity_value
from tucoopy.solutions import gately_point, shapley_value, tau_value


def _random_game(rng: random.Random, n: int) -> Game:
    values = {m: float(rng.randint(0, 6)) for m in range(1, (1 << n) - 1)}
    values[0] = 0.0
    values[(1 << n) - 1] = float(rng.randint(8, 14))
    for i in range(n):
        values[1 << i] = 0.0
    return Game(n_players=n, v=values)


def _bankruptcy(estate: float, claims: list[float]) -> Game:
    n = len(claims)
    return Game.from_value_function(
        n_players=n,
        value_fn=lambda s: max(0.0, estate - sum(claims[j] for j in range(n) if j not in s)),
    )


def _lex_excess(game: Game, x: list[float]) -> list[float]:
    n = game.n_players
    return sorted(
        (
            game.value(m) - sum(x[i] for i in range(n) if m >> i & 1)
            for m in range(1, (1 << n) - 1)
        ),
        reverse=True,
    )


# --- nucleolus family -------------------------------------------------------


@pytest.mark.parametrize(
    ("estate", "expected"),
    [
        (100.0, [100 / 3, 100 / 3, 100 / 3]),
        (200.0, [50.0, 75.0, 75.0]),
        (300.0, [50.0, 100.0, 150.0]),
    ],
)
def test_nucleolus_reproduces_the_talmud_division(estate: float, expected: list[float]) -> None:
    """Aumann & Maschler (1985)."""
    pytest.importorskip("scipy")
    from tucoopy.solutions import nucleolus

    game = _bankruptcy(estate, [100.0, 200.0, 300.0])
    assert nucleolus(game).x == pytest.approx(expected, abs=1e-6)


def test_nucleolus_is_lexicographically_minimal_against_samples() -> None:
    pytest.importorskip("scipy")
    from tucoopy.geometry import sample_imputation_set
    from tucoopy.solutions import nucleolus

    rng = random.Random(7)
    for _ in range(15):
        game = _random_game(rng, rng.choice([3, 4]))
        best = _lex_excess(game, nucleolus(game).x)
        for y in sample_imputation_set(game, n_samples=40, seed=1):
            other = _lex_excess(game, y)
            first = next((o - b for b, o in zip(best, other) if abs(o - b) > 1e-6), 0.0)
            assert first >= 0.0


def test_nucleolus_belongs_to_kernel_and_bargaining_set() -> None:
    pytest.importorskip("scipy")
    from tucoopy.geometry import BargainingSet, KernelSet
    from tucoopy.solutions import nucleolus

    rng = random.Random(11)
    for _ in range(10):
        game = _random_game(rng, rng.choice([3, 4]))
        x = nucleolus(game).x
        assert KernelSet(game).contains(x, tol=1e-5)
        assert BargainingSet(game).contains(x)


def test_modiclus_is_self_dual() -> None:
    """The modiclus of a game and of its dual coincide (Sudhoelter)."""
    pytest.importorskip("scipy")
    from tucoopy.solutions import modiclus
    from tucoopy.transforms import dual_game

    rng = random.Random(3)
    for _ in range(6):
        game = _random_game(rng, 3)
        assert modiclus(game).x == pytest.approx(modiclus(dual_game(game)).x, abs=1e-6)


def test_kernel_element_is_in_kernel() -> None:
    pytest.importorskip("numpy")
    from tucoopy.geometry.kernel_set import KernelSet, kernel

    rng = random.Random(5)
    for _ in range(20):
        game = _random_game(rng, rng.choice([3, 4, 5]))
        assert KernelSet(game).contains(kernel(game).x, tol=1e-5)


# --- point solutions --------------------------------------------------------


def test_gately_equalizes_propensity_to_disrupt() -> None:
    game = Game.from_coalitions(
        n_players=3, values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0}
    )
    # Zero-normalized game: Gately splits v(N) proportionally to M_i = v(N) - v(N \ i).
    assert gately_point(game).x == pytest.approx([100 * 80 / 180, 100 * 60 / 180, 100 * 40 / 180])


def test_gately_and_tau_reject_games_where_they_are_undefined() -> None:
    game = Game.from_coalitions(
        n_players=3, values={(0, 1): 10.0, (0, 2): 10.0, (1, 2): 10.0, (0, 1, 2): 10.0}
    )
    with pytest.raises(InvalidGameError):
        gately_point(game)
    bad = Game.from_coalitions(
        n_players=3, values={(0, 1): 20.0, (0, 2): 20.0, (1, 2): 20.0, (0, 1, 2): 10.0}
    )
    with pytest.raises(InvalidGameError):
        tau_value(bad)


def test_solidarity_value_matches_the_definition() -> None:
    """Average over orders of the mean marginal contribution of the forming coalition."""
    rng = random.Random(2)
    n = 4
    game = _random_game(rng, n)
    expected = [0.0] * n
    orders = list(itertools.permutations(range(n)))
    for order in orders:
        mask = 0
        for i in order:
            mask |= 1 << i
            members = [k for k in range(n) if mask >> k & 1]
            expected[i] += sum(game.value(mask) - game.value(mask ^ (1 << k)) for k in members) / len(
                members
            )
    expected = [e / len(orders) for e in expected]
    assert list(solidarity_value(game)) == pytest.approx(expected)
    assert list(solidarity_value(game)) != pytest.approx(shapley_value(game))


def test_egalitarian_shapley_interpolates() -> None:
    game = _random_game(random.Random(4), 3)
    equal = [game.value(7) / 3] * 3
    sh = shapley_value(game)
    assert list(egalitarian_shapley_value(game, alpha=1.0)) == pytest.approx(sh)
    assert list(egalitarian_shapley_value(game, alpha=0.0)) == pytest.approx(equal)
    assert list(egalitarian_shapley_value(game)) == pytest.approx(
        [(a + b) / 2 for a, b in zip(sh, equal)]
    )


def test_stratified_shapley_sampling_is_unbiased() -> None:
    from tucoopy.solutions.shapley import shapley_value_sample_stratified

    game = _random_game(random.Random(9), 5)
    estimate = shapley_value_sample_stratified(game, samples_per_k=1500, seed=1)[0]
    assert estimate == pytest.approx(shapley_value(game), abs=0.25)


# --- game generators --------------------------------------------------------


def test_flow_game_with_custom_terminals() -> None:
    # 2 -> 0 -> 1, with the source and sink at nodes 2 and 1.
    game = flow_game(
        n_players=2, n_nodes=3, edges=[OwnedEdge(2, 0, 5.0, 0), OwnedEdge(0, 1, 3.0, 1)], source=2, sink=1
    )
    assert game.value(0b11) == pytest.approx(3.0)
    assert game.value(0b01) == game.value(0b10) == 0.0


def test_assignment_game_may_leave_players_unmatched() -> None:
    game = assignment_game([[5.0, -2.0], [-3.0, -4.0]])
    assert game.value((1 << game.n_players) - 1) == pytest.approx(5.0)


def test_unanimity_game_rejects_coalition_outside_the_player_set() -> None:
    with pytest.raises(InvalidParameterError):
        unanimity_game([0, 5], n_players=3)


# --- LP backends ------------------------------------------------------------


def test_pulp_backend_agrees_with_scipy() -> None:
    pytest.importorskip("scipy")
    pulp = pytest.importorskip("pulp")
    from tucoopy.backends.lp import _get_pulp_solver, linprog_solve

    try:
        _get_pulp_solver(pulp)
    except MissingOptionalDependencyError:
        pytest.skip("PuLP has no LP solver installed")

    # min x + 2y  s.t.  x + y >= 3 (as <=), x - y = 1, x, y free
    problem = {"A_ub": [[-1.0, -1.0]], "b_ub": [-3.0], "A_eq": [[1.0, -1.0]], "b_eq": [1.0]}
    a, b = (
        linprog_solve([1.0, 2.0], **problem, bounds=(None, None), backend=k)
        for k in ("scipy", "pulp")
    )
    assert list(a.x) == pytest.approx([2.0, 1.0])
    assert list(b.x) == pytest.approx([2.0, 1.0])
    assert b.fun == pytest.approx(a.fun)
    assert list(b.ineqlin.marginals) == pytest.approx(list(a.ineqlin.marginals))
    assert list(b.eqlin.marginals) == pytest.approx(list(a.eqlin.marginals))


def test_chebyshev_center_respects_variable_bounds() -> None:
    pytest.importorskip("scipy")
    from tucoopy.geometry import PolyhedralSet

    box = PolyhedralSet.from_hrep(A_ub=[[1.0, 1.0]], b_ub=[10.0], bounds=[(0.0, 2.0), (0.0, 2.0)])
    center, radius = box.chebyshev_center()
    assert list(center) == pytest.approx([1.0, 1.0])
    assert radius == pytest.approx(1.0)


# --- JSON contract ----------------------------------------------------------


def test_spec_without_labels_validates_against_the_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    from tucoopy.io.animation_spec import build_animation_spec
    from tucoopy.io.schema import animation_spec_schema

    game = weighted_voting_game([2, 1, 1], quota=3)
    spec = build_animation_spec(
        game=game, series_id="s", allocations=[[1.0, 0.0, 0.0]], dt=1.0, series_description=None
    ).to_dict()
    jsonschema.validate(spec, animation_spec_schema())
