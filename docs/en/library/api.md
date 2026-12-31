# API map

The public API is intentionally small at the top level; most functionality lives in the subpackages below. Names listed under a subpackage can be imported directly from it.

## Top level (`tucoopy`)

```py
from tucoopy import Core, Game, glove_game, mask_from_players, nucleolus, shapley_value, weighted_voting_game
```

`nucleolus` needs an LP solver when called. See [Linear programming](../guides/lp_backends.md).

## Subpackages

### `tucoopy.base`

- Games: `Game`, `TabularGame`, `ValueFunctionGame`
- Coalitions (bitmasks): `Coalition`, `all_coalitions`, `subcoalitions`, `players`, `size`, `grand_coalition`, `mask_from_players`, `coalition_sum`, `coalition_sums`
- Imported from their own modules: exceptions (`tucoopy.base.exceptions`), default values (`tucoopy.base.config`), types (`tucoopy.base.types`) and [tolerances](../guides/tolerances.md) (`tucoopy.base.tolerance`)

### `tucoopy.games`

- Voting and markets: `glove_game`, `weighted_voting_game`, `apex_game`, `market_game`, `assignment_game`
- Costs and resources: `airport_game`, `bankruptcy_game`, `cost_sharing_game`, `savings_game`, `mst_game`, `flow_game` (with `OwnedEdge`), `production_game`
- Building blocks: `additive_game`, `unanimity_game`

### `tucoopy.solutions`

- Marginal contributions: `shapley_value`, `shapley_value_sample`, `weighted_shapley_value`, `banzhaf_value`, `normalized_banzhaf_value`, `weighted_banzhaf_value`, `semivalue`, `owen_value`, `myerson_value`
- Complaints (LP): `nucleolus`, `prenucleolus`, `per_capita_nucleolus`, `per_capita_prenucleolus`, `proportional_nucleolus`, `disruption_nucleolus`, `modiclus`
- Complaints in fractions, without LP: `exact_nucleolus`, `exact_prenucleolus`
- Verification: `verify_nucleolus`, `verify_prenucleolus`
- Compromises: `tau_value`, `utopia_payoff`, `minimal_rights`, `gately_point`
- Simple divisions: `egalitarian_value`, `cis_value`, `ensc_value`, `esd_value`, `proportional_value`
- By name: `solve`
- Result objects: `NucleolusResult`, `ExactNucleolusResult`, `NucleolusCheck`, `ModiclusResult`, `GatelyResult`, `OwenResult`, `MyersonResult`, `SolveResult`

### `tucoopy.geometry`

- Stability: `Core`, `EpsilonCore`, `LeastCore`, `KernelSet`, `PreKernelSet`, `BargainingSet`, `MasColellBargainingSet`
- Reference sets: `ImputationSet`, `PreImputationSet`, `CoreCover`, `ReasonableSet`, `WeberSet`
- Tools: `PolyhedralSet`, `core_polyhedron`, `sample_imputation_set`, `project_to_imputation`, `imputation_lower_bounds`, `project_allocation`, `allocation_to_barycentric_imputation`, `marginal_vector`, `mean_marginal_vector`, `weber_marginal_vectors`, `weber_sample`
- Computing one element: `least_core`, `least_core_point`, `least_core_epsilon_star`, `kernel`, `prekernel`
- Result objects: `LeastCoreResult`, `LeastCorePointResult`, `KernelResult`, `PreKernelResult`, `KernelCheckResult`, `PreKernelCheckResult`, `PairSurplusDiagnostics`, `BargainingCheckResult`, `MasColellCheckResult`, `CoalitionObjection`, `Objection`, `ImputationProjection`

### `tucoopy.diagnostics`

- Excesses: `excesses`, `max_excess`, `tight_coalitions`
- Membership: `is_efficient`, `is_individually_rational`, `is_imputation`, `is_in_core`, `is_in_epsilon_core`, `check_allocation`
- Explanations: `core_diagnostics`, `core_violations`, `explain_core_membership`, `epsilon_core_diagnostics`, `least_core_diagnostics`, `imputation_diagnostics`, `core_cover_diagnostics`, `reasonable_set_diagnostics`, `linprog_diagnostics`, `blocking_regions`
- LP and highlights for the renderer: `explain_linprog`, `build_lp_explanations`, `core_frame_highlight`
- Result objects: `AllocationChecks`, `TightCoalitions`, `CoreDiagnostics`, `CoreViolation`, `EpsilonCoreDiagnostics`, `EpsilonCoreViolation`, `LeastCoreDiagnostics`, `ImputationDiagnostics`, `BoxBoundSetDiagnostics`, `BoundViolation`, `LinprogDiagnostics`, `BlockingRegions`, `BlockingRegion`

### `tucoopy.properties`

- `is_monotone`, `is_superadditive`, `is_convex`, `is_concave`, `is_essential`, `is_normalized`
- `is_simple_game`, `validate_simple_game`, `is_weighted_voting_game`, `find_integer_weighted_voting_representation`
- `is_cost_game`, `validate_cost_game`
- `balancedness_check` (LP)

### `tucoopy.power`

- Indices: `shapley_shubik_index`, `banzhaf_index`, `coleman_collectivity_power_to_act`, `coleman_prevent_index`, `coleman_initiate_index`, `rae_index`, `johnston_index`, `deegan_packel_index`, `holler_index`, `koenig_brauninger_index`
- Fast versions for integer weights: `shapley_shubik_index_weighted_voting`, `banzhaf_index_weighted_voting`
- Values for general games: `solidarity_value`, `egalitarian_shapley_value`

### `tucoopy.structured`

- From the data, without going through the coalitions: `airport_shapley`, `airport_nucleolus`, `bankruptcy_shapley`, `bankruptcy_nucleolus`, `rules_shapley`, `tree_shapley`, `tree_nucleolus`
- Games written as rules: `Rule`, `rules_game`
- Networks with the shape of a tree: `tree_game`

### `tucoopy.transforms`

- `mobius_transform`, `inverse_mobius_transform`, `harsanyi_dividends`, `to_dense_values`
- `scale_game`, `shift_game`, `affine_game`, `add_games`, `sub_games`
- `dual_game`, `subgame`, `restrict_to_players`, `myerson_restriction`

### `tucoopy.uncertainty`

- Games with unknown values: `IncompleteGame`, `has_extension`, `value_bounds`, `shapley_bounds`, `check_stability`
- Results: `ValueBounds`, `StabilityCheck`

### `tucoopy.io`

- Animation spec: `AnimationSpec`, `GameSpec`, `SeriesSpec`, `FrameSpec`, `CharacteristicEntry`, `build_animation_spec`, `game_to_spec`, `series_from_allocations`, `spec_from_json`
- Games as JSON: `game_to_wire_dict`, `game_from_wire_dict`, `game_from_animation_spec`
- Analysis and schemas: `build_analysis`, `animation_spec_schema`, `game_schema`, `write_schema`, `check_schema_version`, `SCHEMA_VERSION`
- Reading a spec: `get_field`, `analysis_sets`, `analysis_solutions`, `select_frame_allocation`

### `tucoopy.viz`

- `plot_segment`, `plot_ternary`, `plot_spec_segment`, `plot_spec_ternary`

### `tucoopy.backends`

- `linprog_solve`, `LinprogResult`, `ConstraintInfo`, `LinprogFailure`
