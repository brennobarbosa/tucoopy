# Changelog

This file tracks user-facing changes in `tucoopy` (Python package).

The project is currently in the `0.x` series (Alpha). The API is stabilizing, but
breaking changes may still occur. When possible, changes are documented here.

## Unreleased

### Added
- Project hardening checklist (CI, public API, deprecation policy).
- `build_analysis` now includes `nucleolus` under `analysis.solutions` when an LP backend is available.
- LP `backend="auto"` (new default): SciPy when installed, PuLP otherwise.
- `additive`, `market` and `production` generators exported from `tucoopy.games`.
- PuLP 4 support; the `lp_alt` extra now installs CBC and NumPy.

### Changed
- Documentation and examples organization (ongoing).
- **Breaking**: `modiclus` ranks all pairs of coalitions, including the empty and the grand one
  (Sudhoelter's definition), instead of proper coalitions only.
- **Breaking**: `solidarity_value` is the Nowak-Radzik value, `egalitarian_shapley_value` mixes the
  Shapley value with equal division (`alpha=0.5` by default), and the Koenig-Brauninger index is
  the share of winning coalitions containing the player (it does not add up to 1).
- **Breaking**: `tau_value` and `gately_point` raise `InvalidGameError` where they are undefined.
- **Breaking**: weighted voting helpers that need integer weights reject fractional ones.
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
