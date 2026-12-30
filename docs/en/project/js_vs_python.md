# JS vs Python (renderer vs library)

Python produces JSON and JavaScript renders it. This repository contains **the Python library** (`tucoopy`) and the JSON schemas used by `tucoopy.io`. The renderer, `@tucoopjs/core`, lives in the `tucoopjs` repository.

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

The main compatibility boundary is the **JSON contract** (schemas), not internal architecture.

## What the browser-side renderer typically does

`@tucoopjs/core` can:

- validate specs against the schema;
- render allocations/sets/diagnostics (Canvas/SVG);
- fill in cheap analysis for up to 4 players with `deriveAnalysis`: Shapley and Banzhaf values, and the imputation, core and Weber sets.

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
3. The renderer only **renders** and optionally fills in missing cheap pieces for very small `n`.

## See also

- [Animation spec](../guides/animation_spec.md) (how to generate specs in Python)
- [Analysis contract](../guides/analysis_contract.md) (what goes into `analysis`)

