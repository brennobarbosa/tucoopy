# JS vs Python (renderer vs library)

Python computes and JavaScript draws. This repository contains **the Python library** (`tucoopy`) and the JSON schemas used by `tucoopy.io`. The renderer, `tucoopjs`, lives in the `tucoopjs` repository.

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

The main compatibility boundary is the **JSON contract** (schemas), not internal architecture.

## What the browser-side renderer typically does

`tucoopjs` can:

- read the game from a spec, in place of a game written by hand;
- draw games with 2 to 4 players, with values and splits that can be changed on the screen;
- compute the core, the Shapley value and the nucleolus again as the values change. Its tests check that the results are the same as in Python.

See [Games from Python](https://brennobarbosa.github.io/tucoopjs/guides/python/).

## What should stay in Python

Rule of thumb: anything that depends on **LP** or is numerically delicate should be computed in Python.

Typical examples:

- least-core, nucleolus, modiclus (LP)
- balancedness (Bondareva-Shapley via LP)
- bargaining set (expensive; sampling/LP)
- kernel/pre-kernel (iterative; numerically sensitive)
- vertex enumeration and higher-dimensional projections

A reasonable pipeline is:

1. Run Python to compute `analysis` (solutions, sets, diagnostics).
2. Export the JSON spec.
3. The browser draws the game, and an allocation computed in Python can be the starting point.

## See also

- [Animation spec](../guides/animation_spec.md) (how to generate specs in Python)
- [Analysis contract](../guides/analysis_contract.md) (what goes into `analysis`)

