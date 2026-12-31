# Mapa da API

Esta página lista os nomes públicos da biblioteca. O pacote principal expõe apenas alguns deles, por conveniência, e os demais ficam nos subpacotes. Todo nome listado em um subpacote pode ser importado diretamente dele.

## Pacote principal (`tucoopy`)

```py
from tucoopy import Core, Game, glove_game, mask_from_players, nucleolus, shapley_value, weighted_voting_game
```

A função `nucleolus` precisa de um backend de programação linear (PL) quando é chamada. O mesmo vale para os itens marcados com PL nesta página. Veja [Backends de programação linear](../guides/lp_backends.md).

## Subpacotes

### `tucoopy.base`

- Jogos: `Game`, `TabularGame`, `ValueFunctionGame`
- Coalizões (máscaras de bits): `Coalition`, `all_coalitions`, `subcoalitions`, `players`, `size`, `grand_coalition`, `mask_from_players`, `coalition_sum`, `coalition_sums`

### `tucoopy.games`

- Votação e mercados: `glove_game`, `weighted_voting_game`, `apex_game`, `market_game`, `assignment_game`
- Custos e recursos: `airport_game`, `bankruptcy_game`, `cost_sharing_game`, `savings_game`, `mst_game`, `flow_game` (com `OwnedEdge`), `production_game`
- Blocos básicos: `additive_game`, `unanimity_game`

### `tucoopy.solutions`

- Contribuições marginais: `shapley_value`, `shapley_value_sample`, `weighted_shapley_value`, `banzhaf_value`, `normalized_banzhaf_value`, `weighted_banzhaf_value`, `semivalue`, `owen_value`, `myerson_value`
- Reclamações (PL): `nucleolus`, `prenucleolus`, `modiclus`
- Soluções de compromisso: `tau_value`, `utopia_payoff`, `minimal_rights`, `gately_point`
- Divisões simples: `egalitarian_value`, `cis_value`, `ensc_value`, `esd_value`, `proportional_value`
- Escolha pelo nome: `solve`

### `tucoopy.geometry`

- Estabilidade: `Core`, `EpsilonCore`, `LeastCore`, `KernelSet`, `PreKernelSet`, `BargainingSet`
- Conjuntos de referência: `ImputationSet`, `PreImputationSet`, `CoreCover`, `ReasonableSet`, `WeberSet`
- Ferramentas: `PolyhedralSet`, `sample_imputation_set`, `project_to_imputation`, `imputation_lower_bounds`, `project_allocation`, `allocation_to_barycentric_imputation`, `marginal_vector`, `mean_marginal_vector`, `weber_marginal_vectors`, `weber_sample`

As funções que calculam um único ponto desses conjuntos devem ser importadas dos respectivos módulos: `tucoopy.geometry.least_core_set.least_core`, `tucoopy.geometry.kernel_set.kernel`, `tucoopy.geometry.kernel_set.prekernel`.

### `tucoopy.diagnostics`

- Excessos: `excesses`, `max_excess`, `tight_coalitions`
- Pertinência: `is_efficient`, `is_individually_rational`, `is_imputation`, `is_in_core`, `is_in_epsilon_core`, `check_allocation`
- Explicações: `core_diagnostics`, `core_violations`, `explain_core_membership`, `epsilon_core_diagnostics`, `least_core_diagnostics`, `imputation_diagnostics`, `core_cover_diagnostics`, `reasonable_set_diagnostics`, `linprog_diagnostics`, `blocking_regions`

### `tucoopy.properties`

- `is_monotone`, `is_superadditive`, `is_convex`, `is_concave`, `is_essential`, `is_normalized`
- `is_simple_game`, `validate_simple_game`, `is_weighted_voting_game`, `find_integer_weighted_voting_representation`
- `is_cost_game`, `validate_cost_game`
- `balancedness_check` (PL)

### `tucoopy.power`

- Índices: `shapley_shubik_index`, `banzhaf_index`, `coleman_collectivity_power_to_act`, `coleman_prevent_index`, `coleman_initiate_index`, `rae_index`, `johnston_index`, `deegan_packel_index`, `holler_index`, `koenig_brauninger_index`
- Versões rápidas para pesos inteiros: `shapley_shubik_index_weighted_voting`, `banzhaf_index_weighted_voting`
- Valores para jogos gerais: `solidarity_value`, `egalitarian_shapley_value`

### `tucoopy.transforms`

- `mobius_transform`, `inverse_mobius_transform`, `harsanyi_dividends`, `to_dense_values`
- `scale_game`, `shift_game`, `affine_game`, `add_games`, `sub_games`
- `dual_game`, `subgame`, `restrict_to_players`, `myerson_restriction`

### `tucoopy.io`

- Especificação de animação: `AnimationSpec`, `GameSpec`, `SeriesSpec`, `FrameSpec`, `build_animation_spec`, `game_to_spec`, `series_from_allocations`, `spec_from_json`
- Jogos em JSON: `game_to_wire_dict`, `game_from_wire_dict`, `game_from_animation_spec`
- Análise e esquemas JSON: `build_analysis`, `animation_spec_schema`, `game_schema`, `write_schema`

### `tucoopy.viz`

- `plot_segment`, `plot_ternary`, `plot_spec_segment`, `plot_spec_ternary`

### `tucoopy.backends`

- `linprog_solve`, `LinprogResult`, `LinprogFailure`
