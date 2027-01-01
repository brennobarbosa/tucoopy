# Changelog

This file tracks user-facing changes in `tucoopy` (Python package).

The project is currently in the `0.x` series (Alpha). The API is stabilizing, but
breaking changes may still occur. When possible, changes are documented here.

## 0.3.0

Lighter to install, easier to check and able to run in a web page with Pyodide. Entries marked **Breaking** may need
changes in your code. The most likely ones are the exception `TucoopyError`, which has a new name, and code that calls
`linprog_solve` directly.

### Changed
- **Breaking**: linear programs are solved by HiGHS through `highspy`, a package of about 3 MB, instead of SciPy or
  PuLP. `tucoopy[lp]` installs it, also in Pyodide, and the extra `lp_alt` no longer exists. `linprog_solve` has no
  `backend` and `method` arguments, always returns a `LinprogResult` and passes `options` to HiGHS with the names that
  HiGHS uses. Matrices must be dense. `SciPyLPBackend` and the protocol `LPBackend` were removed.
- `plot_segment` draws games with 2 players on a ruler, with a scale for each player and a row for each set and
  solution, instead of a diagonal in the plane. `plot_ternary` has the scale of each player on its own side of the
  triangle. In both, allocations that are not efficient are drawn at the closest efficient one.
- `extreme_points` and the `vertices` methods use the double description method. The core of a 6-player
  convex game (720 vertices) takes about 0.2 s; it did not finish in 12 s before. The default limit is
  now 7 players instead of 6.
- **Breaking**: `proportional_value` raises `InvalidGameError` when the singleton values add up to zero and
  `v(N)` does not, instead of returning a vector of zeros.
- **Breaking**: `mst_game` rejects asymmetric weights, and `production_game` rejects resources that do not
  match the prices.
- `BargainingSet` tries all coalitions by default (`max_objections_per_pair=None`).
- **Breaking**: `chebyshev_center` returns the largest ball inside the smallest affine subspace that contains
  the set, so the radius of the core and of other sets in the hyperplane `x(N) = v(N)` is larger than before
  (for 2 players, by a factor of `sqrt(2)`) and the center may be different. It also handles sets with an even
  smaller dimension, a single point (radius 0) and unbounded sets (infinite radius).
- **Breaking**: the base exception `tucoopyError` is now called `TucoopyError`. Replace the name in `except` clauses
  and imports; the other exceptions keep their names.
- **Breaking**: `Game` rejects values that are not finite (`nan` and `inf`).
- **Breaking**: `contains`, `is_efficient` and `is_individually_rational` raise `InvalidParameterError` when the
  allocation has the wrong length. They returned `False`, and `is_efficient` could return `True`.
- **Breaking**: `coalition_sum` raises `InvalidParameterError` instead of `InvalidCoalitionError` when `x` has
  the wrong length, like the other functions.
- **Breaking**: version 0.2.0 of the JSON format. `analysis.core` (use `analysis.sets.core`) and
  `analysis.meta.contract_version` no longer exist, and `build_animation_spec` always writes the current version,
  without the `schema_version` parameter. `game_from_animation_spec` rejects versions it cannot read and repeated
  coalitions. Specs in version 0.1 can still be read.
- `build_animation_spec(include_frame_diagnostics=True)` writes the fields described in the guides, including
  `blocking_coalition_mask` and `blocking_players`.
- `AnimationSpec.to_json` raises `InvalidSpecError` for `nan` and infinite numbers, which made invalid JSON files.
- Comparisons add to `tol` a margin of `1e-11` times the size of the values, except with `tol=0`. Games with
  large values no longer fail membership tests because of rounding errors.
- Data are rescaled before calling the LP solver, so the unit of the game does not affect the results.
- The same mistake gives the same error message everywhere: wrong length, too many players, missing values.

### Added
- `MasColellBargainingSet`: the bargaining set of Mas-Colell (1989), in which coalitions object and answer.
- `tucoopy.geometry` exports `least_core`, `least_core_point`, `least_core_epsilon_star`, `kernel`,
  `prekernel`, `core_polyhedron` and the result classes.
- `tucoopy.base.tolerance`, with the margin used in comparisons.
- `tucoopy.structured`: Shapley value and nucleolus of airport, bankruptcy and tree games (distribution networks) from
  their data, and Shapley value of games written as rules, without going through the coalitions. They work with hundreds of players.
- `tucoopy.uncertainty`: games in which only some values are known (`IncompleteGame`). Limits for the missing values
  and for the Shapley value, and stability of an allocation in all, some or none of the possible games.
- `exact_nucleolus` and `exact_prenucleolus`: results in fractions, without a solver.
- `verify_nucleolus` and `verify_prenucleolus`: check an allocation by Kohlberg's criterion and, when it is not the
  solution, return a transfer that improves it.
- `tucoopy.solutions` exports `per_capita_nucleolus`, `per_capita_prenucleolus`, `proportional_nucleolus` and
  `disruption_nucleolus`. The versions in `tucoopy.solutions.nucleolus` did not require individual rationality, and
  the disruption nucleolus did not follow the definition of Littlechild and Vaidya.
- Tests compare the results with [coopgame](https://github.com/matsu7874/coopgame), a library written in Rust.
- `SCHEMA_VERSION` and `check_schema_version` in `tucoopy.io`, and example specs in `tests/specs`, tested here and
  in tucoopjs.

### Removed
- `tucoopy.backends.fallback`, which nothing used.

### Fixed
- `contains` rejects allocations with `nan` or infinite values. `Core` and other sets answered `True`.
- `prekernel` could return a point outside the prekernel when the iteration did not converge. It now returns the
  prenucleolus in that case (an LP backend is needed).
- `ensc_value` did not distribute `v(N)`: the payoffs did not add up to it.
- `extreme_points` lost vertices when the values of the game were large (from about 1e6), and could return
  points that are not vertices.
- `BargainingSet` could accept points outside the set in games with 6 players or more (above the default
  `n_max`), because it tried only 8 coalitions per pair of players.
- `sample_points_hit_and_run` returned no points with redundant equalities, and failed when the
  polyhedron was a single point.
- `plot_segment` did not draw sets with a single point.

### Documentation
- The Python examples of the page about the nucleolus can be edited and run in the browser, and the drawing follows
  the game of the example.
- New guide on numerical tolerances, a definition of what is public and stable, and reference pages for the
  CIS, ENSC, ESD, egalitarian and proportional values.
- All examples of the API reference now run and are tested. More than 60 did not run or showed wrong results.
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
