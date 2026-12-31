# Mapa da API

Esta página lista os nomes públicos da biblioteca. O pacote principal expõe apenas alguns deles, por conveniência, e os demais ficam nos subpacotes. Todo nome listado em um subpacote pode ser importado diretamente dele.

## Pacote principal (`tucoopy`)

```py
from tucoopy import Core, Game, glove_game, mask_from_players, nucleolus, shapley_value, weighted_voting_game
```

A função `nucleolus` precisa de um solver de programação linear (PL) quando é chamada. O mesmo vale para os itens marcados com PL nesta página. Veja [Programação linear](../guides/lp_backends.md).

## Subpacotes

### `tucoopy.base`

- Jogos: `Game`, `TabularGame`, `ValueFunctionGame`
- Coalizões (máscaras de bits): `Coalition`, `all_coalitions`, `subcoalitions`, `players`, `size`, `grand_coalition`, `mask_from_players`, `coalition_sum`, `coalition_sums`
- Importados dos próprios módulos: exceções (`tucoopy.base.exceptions`), valores padrão (`tucoopy.base.config`), tipos (`tucoopy.base.types`) e [tolerâncias](../guides/tolerances.md) (`tucoopy.base.tolerance`)

### `tucoopy.games`

- Votação e mercados: `glove_game`, `weighted_voting_game`, `apex_game`, `market_game`, `assignment_game`
- Custos e recursos: `airport_game`, `bankruptcy_game`, `cost_sharing_game`, `savings_game`, `mst_game`, `flow_game` (com `OwnedEdge`), `production_game`
- Blocos básicos: `additive_game`, `unanimity_game`

### `tucoopy.solutions`

- Contribuições marginais: `shapley_value`, `shapley_value_sample`, `weighted_shapley_value`, `banzhaf_value`, `normalized_banzhaf_value`, `weighted_banzhaf_value`, `semivalue`, `owen_value`, `myerson_value`
- Reclamações (PL): `nucleolus`, `prenucleolus`, `per_capita_nucleolus`, `per_capita_prenucleolus`, `proportional_nucleolus`, `disruption_nucleolus`, `modiclus`
- Reclamações em frações, sem PL: `exact_nucleolus`, `exact_prenucleolus`
- Verificação: `verify_nucleolus`, `verify_prenucleolus`
- Soluções de compromisso: `tau_value`, `utopia_payoff`, `minimal_rights`, `gately_point`
- Divisões simples: `egalitarian_value`, `cis_value`, `ensc_value`, `esd_value`, `proportional_value`
- Escolha pelo nome: `solve`
- Objetos de resultado: `NucleolusResult`, `ExactNucleolusResult`, `NucleolusCheck`, `ModiclusResult`, `GatelyResult`, `OwenResult`, `MyersonResult`, `SolveResult`

### `tucoopy.geometry`

- Estabilidade: `Core`, `EpsilonCore`, `LeastCore`, `KernelSet`, `PreKernelSet`, `BargainingSet`, `MasColellBargainingSet`
- Conjuntos de referência: `ImputationSet`, `PreImputationSet`, `CoreCover`, `ReasonableSet`, `WeberSet`
- Ferramentas: `PolyhedralSet`, `core_polyhedron`, `sample_imputation_set`, `project_to_imputation`, `imputation_lower_bounds`, `project_allocation`, `allocation_to_barycentric_imputation`, `marginal_vector`, `mean_marginal_vector`, `weber_marginal_vectors`, `weber_sample`
- Cálculo de um elemento: `least_core`, `least_core_point`, `least_core_epsilon_star`, `kernel`, `prekernel`
- Objetos de resultado: `LeastCoreResult`, `LeastCorePointResult`, `KernelResult`, `PreKernelResult`, `KernelCheckResult`, `PreKernelCheckResult`, `PairSurplusDiagnostics`, `BargainingCheckResult`, `MasColellCheckResult`, `CoalitionObjection`, `Objection`, `ImputationProjection`

### `tucoopy.diagnostics`

- Excessos: `excesses`, `max_excess`, `tight_coalitions`
- Pertinência: `is_efficient`, `is_individually_rational`, `is_imputation`, `is_in_core`, `is_in_epsilon_core`, `check_allocation`
- Explicações: `core_diagnostics`, `core_violations`, `explain_core_membership`, `epsilon_core_diagnostics`, `least_core_diagnostics`, `imputation_diagnostics`, `core_cover_diagnostics`, `reasonable_set_diagnostics`, `linprog_diagnostics`, `blocking_regions`
- PL e destaques para o renderizador: `explain_linprog`, `build_lp_explanations`, `core_frame_highlight`
- Objetos de resultado: `AllocationChecks`, `TightCoalitions`, `CoreDiagnostics`, `CoreViolation`, `EpsilonCoreDiagnostics`, `EpsilonCoreViolation`, `LeastCoreDiagnostics`, `ImputationDiagnostics`, `BoxBoundSetDiagnostics`, `BoundViolation`, `LinprogDiagnostics`, `BlockingRegions`, `BlockingRegion`

### `tucoopy.properties`

- `is_monotone`, `is_superadditive`, `is_convex`, `is_concave`, `is_essential`, `is_normalized`
- `is_simple_game`, `validate_simple_game`, `is_weighted_voting_game`, `find_integer_weighted_voting_representation`
- `is_cost_game`, `validate_cost_game`
- `balancedness_check` (PL)

### `tucoopy.power`

- Índices: `shapley_shubik_index`, `banzhaf_index`, `coleman_collectivity_power_to_act`, `coleman_prevent_index`, `coleman_initiate_index`, `rae_index`, `johnston_index`, `deegan_packel_index`, `holler_index`, `koenig_brauninger_index`
- Versões rápidas para pesos inteiros: `shapley_shubik_index_weighted_voting`, `banzhaf_index_weighted_voting`
- Valores para jogos gerais: `solidarity_value`, `egalitarian_shapley_value`

### `tucoopy.structured`

- A partir dos dados, sem percorrer as coalizões: `airport_shapley`, `airport_nucleolus`, `bankruptcy_shapley`, `bankruptcy_nucleolus`, `rules_shapley`, `tree_shapley`, `tree_nucleolus`
- Jogos escritos como regras: `Rule`, `rules_game`
- Redes em forma de árvore: `tree_game`

### `tucoopy.transforms`

- `mobius_transform`, `inverse_mobius_transform`, `harsanyi_dividends`, `to_dense_values`
- `scale_game`, `shift_game`, `affine_game`, `add_games`, `sub_games`
- `dual_game`, `subgame`, `restrict_to_players`, `myerson_restriction`

### `tucoopy.uncertainty`

- Jogos com valores desconhecidos: `IncompleteGame`, `has_extension`, `value_bounds`, `shapley_bounds`, `check_stability`
- Resultados: `ValueBounds`, `StabilityCheck`

### `tucoopy.io`

- Especificação de animação: `AnimationSpec`, `GameSpec`, `SeriesSpec`, `FrameSpec`, `CharacteristicEntry`, `build_animation_spec`, `game_to_spec`, `series_from_allocations`, `spec_from_json`
- Jogos em JSON: `game_to_wire_dict`, `game_from_wire_dict`, `game_from_animation_spec`
- Análise e esquemas JSON: `build_analysis`, `animation_spec_schema`, `game_schema`, `write_schema`, `check_schema_version`, `SCHEMA_VERSION`
- Leitura de uma especificação: `get_field`, `analysis_sets`, `analysis_solutions`, `select_frame_allocation`

### `tucoopy.viz`

- `plot_segment`, `plot_ternary`, `plot_spec_segment`, `plot_spec_ternary`

### `tucoopy.backends`

- `linprog_solve`, `LinprogResult`, `ConstraintInfo`, `LinprogFailure`
