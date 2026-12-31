"""Reading and writing games, and the diagnostics of the sets given by bounds."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random

import pytest

from tucoopy import Game
from tucoopy.base.exceptions import InvalidGameError, InvalidParameterError, InvalidSpecError
from tucoopy.base.game import ValueFunctionGame
from tucoopy.diagnostics import is_in_core, is_in_epsilon_core
from tucoopy.diagnostics.core_diagnostics import (
    core_diagnostics,
    core_violations,
    excesses,
    explain_core_membership,
    max_excess,
    tight_coalitions,
)
from tucoopy.geometry import CoreCover, ImputationSet, ReasonableSet
from tucoopy.io.animation_spec import build_animation_spec
from tucoopy.io.game_spec import (
    game_from_animation_spec,
    game_from_wire_dict,
    game_to_wire_dict,
    select_frame_allocation,
    spec_from_json,
)
from tucoopy.io.schema import animation_spec_schema, game_schema, write_schema

G = Game.from_coalitions(
    n_players=3,
    values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120},
    player_labels=["a", "b", "ç"],
)
SPEC = build_animation_spec(
    G,
    series_id="s",
    allocations=[[120, 0, 0], [60, 40, 20], [40, 40, 40]],
    dt=0.5,
    include_analysis=False,
)


# --- games as JSON ----------------------------------------------------------------------


def test_wire_format_round_trip() -> None:
    assert game_from_wire_dict(json.loads(json.dumps(game_to_wire_dict(G)))) == G
    unlabeled = Game(1, {0: 0.0, 1: 2.5})
    assert game_from_wire_dict(game_to_wire_dict(unlabeled)) == unlabeled
    assert game_from_wire_dict({"n_players": 1, "values": {"1": 2.5}}) == unlabeled


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"n_players": 0, "values": {}},
        {"n_players": "2", "values": {}},
        {"n_players": 2},
        {"n_players": 2, "values": {"x": 1}},
        {"n_players": 2, "values": {"1": "high"}},
    ],
)
def test_wire_format_rejects_bad_data(data) -> None:
    with pytest.raises(InvalidSpecError):
        game_from_wire_dict(data)


def test_a_spec_can_be_read_from_text_bytes_or_file(tmp_path: Path) -> None:
    text = SPEC.to_json()
    path = tmp_path / "spec.json"
    path.write_text(text, encoding="utf-8")
    for source in (SPEC, text, text.encode("utf-8"), path, str(path)):
        assert game_from_animation_spec(source) == G


def test_reading_a_bad_spec() -> None:
    with pytest.raises(InvalidSpecError):
        spec_from_json("[1, 2]")
    with pytest.raises(InvalidParameterError):
        spec_from_json(3)  # type: ignore[arg-type]
    for game in (
        {"n_players": 0},
        {"n_players": 2},
        {"n_players": 2, "characteristic_function": [{"coalition_mask": "1", "value": 1}]},
        {"n_players": 2, "characteristic_function": [{"coalition_mask": 1, "value": "x"}]},
    ):
        with pytest.raises(InvalidSpecError):
            game_from_animation_spec({"game": game})


def test_frame_selection() -> None:
    def pick(**kwargs):
        args = {"series_id": None, "frame_index": None, "t": None, **kwargs}
        return select_frame_allocation(SPEC, **args)

    assert pick() == [120, 0, 0]
    assert pick(series_id="s", frame_index=1) == [60, 40, 20]
    assert pick(frame_index=99) == [40, 40, 40]
    assert pick(t=0.6) == [60, 40, 20]
    with pytest.raises(InvalidSpecError):
        pick(series_id="other")


def test_write_schema(tmp_path: Path) -> None:
    for which, schema in (("animation_spec", animation_spec_schema()), ("game", game_schema())):
        path = tmp_path / f"{which}.json"
        write_schema(path, which=which)
        assert json.loads(path.read_text(encoding="utf-8")) == schema
    with pytest.raises(InvalidParameterError):
        write_schema(tmp_path / "x.json", which="other")


# --- game objects -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_players": 0, "v": {0: 0}},
        {"n_players": 1, "v": {1: 1}},
        {"n_players": 1, "v": {0: 1}},
        {"n_players": 1, "v": {0: 0, 2: 1}},
        {"n_players": 1, "v": {0: 0}, "player_labels": ["a", "b"]},
    ],
)
def test_game_rejects_bad_data(kwargs) -> None:
    with pytest.raises(InvalidGameError):
        Game(**kwargs)


def test_require_complete() -> None:
    with pytest.raises(InvalidGameError):
        Game.from_coalitions(n_players=2, values={3: 1}, require_complete=True)


def test_value_function_game_evaluates_each_coalition_once() -> None:
    calls: list[int] = []

    def worth(S: int) -> float:
        calls.append(S)
        return float(S.bit_count())

    g = ValueFunctionGame(n_players=3, value_fn=worth)
    assert [g.value(S) for S in (0, 3, 3, 7)] == [0, 2, 2, 3]
    assert calls == [3, 7]
    assert g.with_cache({3: 9}).value(3) == 9
    with pytest.raises(InvalidGameError):
        ValueFunctionGame(n_players=0, value_fn=worth)


# --- diagnostics ------------------------------------------------------------------------


def test_core_diagnostics_match_the_definition() -> None:
    rng = Random(0)
    for _ in range(50):
        x = [rng.randint(0, 80), rng.randint(0, 40)]
        x = [float(v) for v in (*x, 120 - sum(x))]
        e = {
            S: G.value(S) - sum(x[i] for i in range(3) if S >> i & 1) for S in range(1, 7)
        }
        worst = max(e.values())
        assert excesses(G, x) == pytest.approx(e)
        assert max_excess(G, x) == pytest.approx(worst)
        assert is_in_core(G, x) == (worst <= 0)
        assert is_in_epsilon_core(G, x, worst + 0.1) and not is_in_epsilon_core(G, x, worst - 0.1)
        assert tight_coalitions(G, x).coalitions == [S for S in e if e[S] == worst]
        found = core_violations(G, x)
        assert {v.coalition_mask for v in found} == {S for S in e if e[S] > 0}
        assert [v.excess for v in found] == sorted((v.excess for v in found), reverse=True)
        assert len(core_diagnostics(G, x, top_k=1).violations) <= 1


def test_excesses_may_include_the_empty_and_the_grand_coalition() -> None:
    e = excesses(G, [60, 40, 10], include_empty=True, include_grand=True)
    assert set(e) == set(range(8)) and e[0] == 0 and e[7] == 10


def test_explanations_of_core_membership() -> None:
    assert explain_core_membership(G, [60, 40, 20])[0].startswith("In the core")
    outside = explain_core_membership(G, [100, 10, 10])
    assert outside[0].startswith("Not in the core") and "players=[1, 2]" in outside[1]
    assert explain_core_membership(G, [200, 200, 200])[0].startswith("Not efficient")
    assert not is_in_epsilon_core(G, [200, 200, 200], 0)


# Bounds for G: singletons are worth 0, the utopia payoffs are 80, 60 and 40, and the
# minimal rights are 20, 0 and 0.
@pytest.mark.parametrize(
    "S, inside, too_low, too_high",
    [
        (ImputationSet(G), [120, 0, 0], [130, -10, 0], None),
        (ReasonableSet(G), [60, 40, 20], [70, 60, -10], [90, 30, 0]),
        (CoreCover(G), [20, 60, 40], [10, 70, 40], [90, 30, 0]),
    ],
    ids=["imputation", "reasonable", "core_cover"],
)
def test_sets_given_by_bounds(S, inside, too_low, too_high) -> None:
    assert S.contains(inside) and S.check(inside).in_set
    assert S.explain(inside)[0].startswith("In the")

    d = S.check(too_low)
    assert not d.in_set and "lower" in {v.kind for v in d.violations}
    assert not S.contains(too_low) and S.explain(too_low)[0].startswith("Violates")
    if too_high is not None:
        d = S.check(too_high)
        assert [(v.player, v.kind, v.bound) for v in d.violations] == [(0, "upper", 80)]
        assert not S.contains(too_high)

    inefficient = [v + 1 for v in inside]
    assert not S.check(inefficient).efficient
    assert S.explain(inefficient)[0].startswith("Not efficient")
    json.dumps(S.check(inside).to_dict())
    with pytest.raises(InvalidParameterError):
        S.check([1, 2])
