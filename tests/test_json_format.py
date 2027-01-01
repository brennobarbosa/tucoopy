"""The JSON format shared with tucoopjs. See `make_specs.py`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from make_specs import SPECS, make_specs
from tucoopy import Game
from tucoopy.base.exceptions import InvalidSpecError
from tucoopy.io import SCHEMA_VERSION, build_animation_spec, game_from_animation_spec
from tucoopy.io.animation_spec import AnimationSpec, game_to_spec

UPDATE = "if the change is intended, run `python tests/make_specs.py`"


def _read(name: str) -> Any:
    return json.loads((SPECS / f"{name}.json").read_text(encoding="utf-8"))


def _assert_same(a: Any, b: Any, where: str) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            _assert_same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), where
        for i, (p, q) in enumerate(zip(a, b)):
            _assert_same(p, q, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-6), where
    else:
        assert a == b, where


def test_specs_are_up_to_date() -> None:
    pytest.importorskip("highspy")
    pytest.importorskip("numpy")
    made = make_specs()
    assert {p.stem for p in SPECS.glob("*.json")} == {*made, "invalid"}
    for name, spec in made.items():
        # Text explanations depend on the solver and are not part of the format.
        written, new = _read(name), json.loads(json.dumps(spec))
        for s in (written, new):
            s.get("analysis", {}).get("diagnostics", {}).pop("lp", None)
        _assert_same(new, written, f"{name} ({UPDATE})")


@pytest.mark.parametrize("name", ["two_players", "three_players", "empty_core", "four_players", "six_players", "game_only"])
def test_reads_every_spec(name: str) -> None:
    spec = _read(name)
    assert spec["schema_version"] == SCHEMA_VERSION
    game = game_from_animation_spec(spec)
    for entry in spec["game"]["characteristic_function"]:
        assert game.value(entry["coalition_mask"]) == entry["value"]


@pytest.mark.parametrize("name", list(_read("invalid")))
def test_rejects_invalid_specs(name: str) -> None:
    with pytest.raises(ValueError):
        game_from_animation_spec(_read("invalid")[name])


def test_reads_the_previous_minor_version() -> None:
    spec = _read("game_only") | {"schema_version": "0.1"}
    assert game_from_animation_spec(spec).n_players == 3


def test_numbers_that_json_cannot_represent_are_rejected(tmp_path: Path) -> None:
    g = Game.from_coalitions(n_players=2, values={3: 1.0})
    spec = AnimationSpec(schema_version=SCHEMA_VERSION, game=game_to_spec(g), series=[], meta={"x": float("inf")})
    with pytest.raises(InvalidSpecError, match="not finite"):
        spec.write_json(tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


def test_frame_diagnostics_have_the_documented_fields() -> None:
    g = Game.from_coalitions(n_players=2, values={1: 1.0, 3: 2.0})
    spec = build_animation_spec(g, series_id="s", allocations=[[0.0, 2.0]], dt=1, include_frame_diagnostics=True)
    highlights = spec.series[0].frames[0].highlights
    assert highlights is not None
    core = highlights["diagnostics"]["core"]
    assert (core["in_core"], core["max_excess"]) == (False, 1.0)
    assert (core["blocking_coalition_mask"], core["blocking_players"]) == (1, [0])
