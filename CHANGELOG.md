# Changelog

This file tracks user-facing changes in `tucoopy` (Python package).

The project is currently in the `0.x` series (Alpha). The API is stabilizing, but
breaking changes may still occur. When possible, changes are documented here.

## Unreleased

### Documentation
- The API reference of the Portuguese site is now in Portuguese. Translations live in `docs/locale/pt_BR.po`.
- Portuguese guides and theory pages rewritten for readability.
- Docstrings: formulas that were not rendered now are, and several wrong statements were corrected (for example,
  `shift_game` and `affine_game` are not strategic equivalences).

## 0.2.0

Several solution concepts returned wrong results in 0.1.0 (see *Fixed*), so upgrading is recommended.

### Moved and removed (breaking)

The set-valued concepts now live only in `tucoopy.geometry`. The old imports fail; there are no aliases.

| 0.1.0 | 0.2.0 |
| --- | --- |
| `tucoopy.solutions`: `least_core`, `least_core_point`, `least_core_epsilon_star`, `LeastCoreResult`, `LeastCorePointResult` | `tucoopy.geometry.least_core_set` |
| `tucoopy.solutions`: `kernel`, `prekernel`, `KernelResult`, `PreKernelResult` | `tucoopy.geometry.kernel_set` |
| `tucoopy.solutions.least_squares_imputation(game, x0)` | `tucoopy.geometry.project_to_imputation(game, x0).x` (check `.feasible`; it does not raise on an empty set) |
| `solve(game, method=...)` with `"least_core"`, `"least_core_point"`, `"kernel"`, `"prekernel"`, `"least_squares"` | call the functions above |

### Added
- Python 3.14 support.
- Theory section of the documentation, with proofs and solved exercises (English and Portuguese).
- `build_analysis` now includes `nucleolus` under `analysis.solutions` when an LP backend is available.
- LP `backend="auto"` (new default): SciPy when installed, PuLP otherwise.
- `additive`, `market` and `production` generators exported from `tucoopy.games`.
- `build_analysis` can sample the kernel and the prekernel (`include_kernel_set`, `include_prekernel_set`).
- `solve` forwards `n_samples` and `seed` to `"shapley_sample"`, and `tol` to the nucleolus, prenucleolus and tau value.
- PuLP 4 support; the `lp_alt` extra now installs CBC and NumPy.

### Changed
- **Breaking**: `modiclus` ranks all pairs of coalitions, including the empty and the grand one
  (Sudhoelter's definition), instead of proper coalitions only.
- **Breaking**: `solidarity_value` is the Nowak-Radzik value, `egalitarian_shapley_value` mixes the
  Shapley value with equal division (`alpha=0.5` by default), and the Koenig-Brauninger index is
  the share of winning coalitions containing the player (it does not add up to 1).
- **Breaking**: `tau_value` and `gately_point` raise `InvalidGameError` where they are undefined.
- **Breaking**: weighted voting helpers that need integer weights reject fractional ones.
- The animation spec schema no longer requires `series`; without it, `select_frame_allocation` returns a
  default allocation instead of `None`.
- `AnimationSpec.to_dict` omits unset optional fields instead of writing `null`.

### Fixed
- `nucleolus`, `prenucleolus` and `modiclus` could stop at a point that was not lexicographically
  optimal (coalitions were frozen because they were tight, not because they had to be).
- `kernel` could return points outside the kernel.
- `gately_point` used the wrong propensity to disrupt.
- Bargaining set membership is now an exact test instead of a heuristic search.
- `shapley_value_sample_stratified` was biased.
- `flow_game` with custom source/sink, `assignment_game` with negative values, and validation of
  the coalition in `unanimity_game`.
- The Chebyshev center of a polyhedron ignored variable bounds.
- PuLP results expose residuals and dual values.

## 0.1.0

Initial public release.
