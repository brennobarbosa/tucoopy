"""
Example specs shared with the tucoopjs repository.

`tests/specs/*.json` are the reference for the JSON format: this package must write
them, and the JavaScript package must read them and reach the same numbers. Run this
file to update them after changing the format, then run `npm run sync:format` in
tucoopjs:

    python tests/make_specs.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tucoopy import Game, glove_game, weighted_voting_game
from tucoopy.io import SCHEMA_VERSION, build_animation_spec, game_to_spec
from tucoopy.io.animation_spec import AnimationSpec

SPECS = Path(__file__).parent / "specs"


def _spec(game: Game, allocations: list[list[float]], description: str, **analysis: Any) -> dict[str, Any]:
    return build_animation_spec(
        game,
        series_id="path",
        allocations=allocations,
        dt=0.5,
        series_description=description,
        include_analysis=True,
        analysis_kwargs={"include_weber": True, **analysis},
        include_frame_diagnostics=True,
        meta={"generator": "tucoopy/tests/make_specs.py"},
    ).to_dict()


def make_specs() -> dict[str, dict[str, Any]]:
    segment = Game.from_coalitions(n_players=2, values={(0,): 1.0, (1,): 2.0, (0, 1): 5.0}, player_labels=["Ana", "Bia"])
    polygon = Game.from_coalitions(
        n_players=3,
        values={(0,): 1.0, (1,): 1.2, (2,): 0.8, (0, 1): 2.8, (0, 2): 2.2, (1, 2): 2.0, (0, 1, 2): 4.0},
        player_labels=["P1", "P2", "P3"],
    )
    pairs = Game.from_coalitions(
        n_players=4,
        values={S: {2: 1.0, 3: 3.0, 4: 6.0}.get(S.bit_count(), 0.0) + 0.5 * (S & 1) for S in range(16)},
    )
    bare = AnimationSpec(schema_version=SCHEMA_VERSION, game=game_to_spec(polygon), series=[]).to_dict()
    del bare["series"]
    return {
        "two_players": _spec(segment, [[1.0, 4.0], [2.0, 3.0], [3.5, 1.5]], "Along the core."),
        "three_players": _spec(
            polygon,
            [[4 / 3, 4 / 3, 4 / 3], [2.2, 1.0, 0.8]],
            "From the equal split to a point outside the imputation set.",
            include_lp_explanations=True,
            include_bargaining=True,
            include_kernel_set=True,
            include_prekernel_set=True,
            bargaining_n_samples=5,
            kernel_n_samples=50,
            prekernel_n_samples=50,
        ),
        "empty_core": _spec(weighted_voting_game([1, 1, 1], 2), [[1 / 3, 1 / 3, 1 / 3]], "Majority game."),
        "four_players": _spec(pairs, [[1.5, 1.5, 1.5, 1.5], [2.0, 2.0, 1.0, 1.0]], "Symmetric but for player 1."),
        "six_players": _spec(glove_game([1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1]), [[0.5, 0.5, 0.25, 0.25, 0.25, 0.25]], "Tables.", bundle_seed=0, bundle_shapley_samples=200),
        "game_only": bare,
    }


if __name__ == "__main__":
    import json

    for name, spec in make_specs().items():
        (SPECS / f"{name}.json").write_text(json.dumps(spec, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        print(name)
