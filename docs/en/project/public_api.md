# Public API

This page defines the part of the library you can rely on when writing your code.

## What is public

A name is public if it appears in the [API map](../library/api.md). Import it from the subpackage where it is listed, not from the inner module that defines it:

```py
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.solutions import shapley_value, nucleolus
from tucoopy.geometry import Core, EpsilonCore, LeastCore
from tucoopy.power import banzhaf_index, shapley_shubik_index
```

The top-level package, `tucoopy`, is small and serves as an entry point. For convenience, it also exposes a few frequently used names: `Game`, `mask_from_players`, `glove_game`, `weighted_voting_game`, `Core`, `shapley_value` and `nucleolus`.

Four modules of `tucoopy.base` are also public and are imported directly: `exceptions`, `config`, `types` and `tolerance`.

Everything else is internal and may change without notice. This includes names that start with an underscore and the location of the inner modules.

## What is stable

These subpackages are stable: `tucoopy.base`, `tucoopy.games`, `tucoopy.solutions`, `tucoopy.geometry`, `tucoopy.properties`, `tucoopy.power`, `tucoopy.structured` and `tucoopy.transforms`. For their public names:

- names, parameters and the attributes of result objects do not change in a patch release (from `0.3.0` to `0.3.1`, for example);
- a change that breaks existing code only happens in a minor release (from `0.3` to `0.4`) while the project is in the `0.x` series, and the changelog explains how to update;
- an invalid argument raises one of the exceptions in `tucoopy.base.exceptions`, all of which derive from the same base class.

A bug fix may change a result that was wrong, even in a patch release. The changelog lists these cases.

## What is not guaranteed

Even in the stable subpackages, do not rely on:

- the last digits of a result, which depend on the solver and on the platform (see [Numerical tolerances](../guides/tolerances.md));
- which element is returned when there are several, as in `least_core_point` and `prekernel`;
- the order of vertices and sampled points;
- the text of error messages;
- the content of `meta` dictionaries.

## What is experimental

These parts can still change in any release:

- `tucoopy.diagnostics`: fields and internal structure of the results;
- `tucoopy.viz`: appearance and parameters of the plots;
- `tucoopy.backends`: solver details in `LinprogResult`;
- `tucoopy.io`: the JSON format, which has [its own version and rules](../guides/animation_spec.md#version).

To become stable, a feature needs a complete NumPy-style docstring, unit tests and a place on this page.
