# Animation spec (Python -> JS contract)

`tucoopy` can emit a JSON "animation spec" that a renderer can consume to draw allocations over time.

Schema files (in this repo):

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

## Version

Every spec has a `schema_version`. The current version is `0.2.0`, available as `SCHEMA_VERSION`. A reader accepts a spec with the same major version and a minor version that is not newer than its own, and rejects any other with an error message.

- New optional fields increase the patch version. Readers ignore fields they do not know.
- Changes that older readers would not understand increase the minor version, while the format is in the `0.x` series, or the major version after that.

What changed in `0.2.0`:

- `analysis.core` no longer exists. Use `analysis.sets.core`.
- `analysis.meta.contract_version` no longer exists. The only version is `schema_version`.
- `schema_version`, repeated coalitions and the value of the empty coalition are now checked when a spec is read.

## Rules that the schema does not express

- Player `i` corresponds to bit `i` of `coalition_mask`: the coalition of the first and third players has mask 5.
- Each coalition appears at most once. The ones left out have value 0, and the empty coalition must have value 0.
- `player_labels` and every allocation have one entry per player.
- Frames are in ascending order of `t`, in seconds.
- In `analysis.sets`, an empty list means that the set is empty. A missing key means that it was not computed.

## Dataclasses

The Python-side data model lives in `tucoopy.io.animation_spec`:

- `AnimationSpec`
- `GameSpec` / `CharacteristicEntry`
- `SeriesSpec` / `FrameSpec`

Helper functions:

- `game_to_spec(game)` converts a `Game` into a `GameSpec` (JSON-friendly).
- `series_from_allocations(...)` builds a `SeriesSpec` from a sequence of allocations.
- `build_animation_spec(...)` builds a "full" `AnimationSpec` (game + analysis + series), with optional highlights.

## Minimal example

```py
from tucoopy import Game, shapley_value
from tucoopy.io import build_animation_spec

g = Game.from_coalitions(
    n_players=3,
    values={
        (): 0.0,
        (0,): 1.0,
        (1,): 1.2,
        (2,): 0.8,
        (0, 1): 2.8,
        (0, 2): 2.2,
        (1, 2): 2.0,
        (0, 1, 2): 4.0,
    },
)

phi = shapley_value(g)
spec = build_animation_spec(
    g,
    series_id="shapley",
    allocations=[phi] * 60,
    dt=1 / 30,
)
print(spec.to_json())
```

Notes:

- `analysis` is intentionally flexible, but it is worth keeping it aligned with the JSON schema.
- `tucoopjs` draws games with 2 to 4 players, and reads only the game from the file. The other fields are for other programs.

## `series` is optional

For hand-written specs (especially in docs), `series` can be omitted (or be an empty array).

When `series` is missing, a consumer may **synthesize a default static series** with a single frame.
We suggest this rule:

- take `v(N)` and singleton values `v({i})` (missing singletons are treated as 0);
- if `v(N) >= sum_i v({i})`, use `x_i = v({i}) + (v(N) - sum_j v({j})) / n`;
- otherwise, use `x_i = v(N) / n` (fallback).

## Per-frame highlights (`series[].frames[].highlights`)

Each frame can carry a `highlights` object with extra UI information (e.g. a tooltip that follows the mouse).

Current (optional) convention used by the examples:

- `frame.highlights.diagnostics.core`: says whether the allocation is in the core (`in_core`), with `max_excess` and `blocking_coalition_mask`. `build_animation_spec` adds it when `include_frame_diagnostics=True`.

## Provenance (`analysis.meta`)

`tucoopy.io.build_analysis(...)` fills an `analysis.meta` block to record:

- `analysis.meta.computed_by`: who generated it (e.g. `tucoopy`)
- `analysis.meta.build_analysis`: flags and parameters (e.g. `max_players`, `tol`, `diagnostics_top_k`)
- `analysis.meta.computed`: which sections were actually included (`solutions`, `sets`, `diagnostics`, `blocking_regions`)

## Diagnostics (`analysis.diagnostics`)

To support the UI (tooltips/tables) without a backend, Python can attach compact diagnostics in `analysis.diagnostics`.

Example: for each point in `analysis.solutions`, `tucoopy.io.build_analysis(...)` can include a summary of core membership:

- `analysis.diagnostics.solutions.<id>.core.in_core`
- `analysis.diagnostics.solutions.<id>.core.max_excess`
- `analysis.diagnostics.solutions.<id>.core.tight_coalitions` (coalitions attaining `max_excess`)
- `analysis.diagnostics.solutions.<id>.core.violations` (top-k blocking coalitions)

There is also `analysis.diagnostics.input` for game-level checks (e.g. `vN`, `sum_singletons`, `essential`, and whether the characteristic function is complete for small `n`).
