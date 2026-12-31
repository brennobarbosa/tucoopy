# Conteúdo de `analysis`

O campo `analysis` de uma [especificação de animação](animation_spec.md) guarda resultados calculados em Python para que a interface possa apenas exibi-los. Esta página explica o significado de cada parte e os limites que se aplicam a ela.

O campo é **opcional**. Quando está presente, seu conteúdo depende do tamanho do jogo:

- com até quatro jogadores, ele pode conter os vértices dos conjuntos de alocações, prontos para serem desenhados;
- com mais jogadores, ele traz tabelas e listas no lugar da geometria.

Esse limite de quatro jogadores é o valor padrão de `max_players`, na função `build_analysis`.

## `analysis.meta`: como a análise foi feita

- `analysis.meta.computed_by`: programa que gerou a análise, por exemplo `tucoopy-py`;
- `analysis.meta.contract_version`: versão do formato descrito nesta página;
- `analysis.meta.build_analysis`: opções usadas, como `max_players`, `tol` e `diagnostics_top_k`;
- `analysis.meta.computed`: seções que foram incluídas, como `solutions`, `sets`, `diagnostics` e `blocking_regions`;
- `analysis.meta.skipped`: seções que foram omitidas e o motivo de cada omissão;
- `analysis.meta.limits`: limites aplicados ao tamanho das listas, como `diagnostics_max_list`.

## `analysis.solutions`: soluções pontuais

Cada solução é identificada por um nome, como `shapley` ou `normalized_banzhaf`, e contém uma alocação no formato `{ "allocation": [x1, ..., xn] }`. O campo `analysis.solutions.*.meta` registra o programa que fez o cálculo (`computed_by`) e o método usado (`method`).

Como o custo desses cálculos é exponencial em `n`, por padrão eles só são feitos quando `n<=max_players`.

## `analysis.sets`: conjuntos de alocações

Estes conjuntos só são exportados quando `n<=max_players`:

- `imputation.vertices`: vértices do conjunto de imputações;
- `core.vertices`: vértices do núcleo;
- `reasonable.vertices`: vértices do conjunto razoável, formado pelas imputações em que ninguém recebe mais que sua maior contribuição;
- `core_cover.vertices`: vértices do *core cover*, em que cada pagamento fica entre os direitos mínimos e o pagamento de utopia;
- `weber.points`: vetores marginais que geram o conjunto de Weber (opcional).

Cada conjunto pode ter um campo `meta` que informa como foi calculado. Se a lista de `vertices` ou `points` for maior que `max_points`, ela é cortada, e o campo `meta.truncated` indica que isso aconteceu.

## `analysis.blocking_regions`: regiões de bloqueio

Para jogos com três jogadores, este campo guarda as regiões do triângulo em que alguma coalizão bloqueia a alocação:

- `coordinate_system`: sistema de coordenadas usado;
- `regions[]`: polígonos, cada um associado a uma coalizão pelo campo `coalition_mask`.

## `analysis.diagnostics`: diagnósticos

Os diagnósticos permitem que a interface explique os resultados em dicas e tabelas.

O campo `analysis.diagnostics.input` descreve o próprio jogo, com informações como `vN`, `sum_singletons` e `essential`. Para jogos pequenos, pode conter também:

- `simple_game`: indica se todos os valores estão em `{0,1}`;
- `monotone_simple_game`: indica se o jogo simples é monótono;
- `monotone_counterexample`: um contraexemplo, quando `monotone_simple_game=false`.

Se faltarem valores de coalizões, elas são listadas em `missing_coalition_masks`. Essa lista pode ser cortada, o que é indicado por `missing_coalition_masks_truncated`, e o total está sempre em `missing_coalition_mask_count`.

O campo `analysis.diagnostics.solutions.<id>.core` explica, para cada solução, por que ela pertence ou não ao núcleo:

- `in_core`: indica se a alocação está no núcleo;
- `max_excess`: o maior excesso entre as coalizões;
- `tight_coalitions`: as coalizões que atingem esse excesso;
- `violations`: as coalizões que mais violam as condições do núcleo.

O guia [Diagnosticando resultados](diagnostics.md) mostra como interpretar esses campos.

### Explicações com programação linear

Quando `include_lp_explanations=true` e `n<=lp_explanations_max_players`, são acrescentados dois diagnósticos:

- `analysis.diagnostics.lp.balancedness_check`: o teste de Bondareva–Shapley, com o certificado de que o núcleo é vazio, se for o caso;
- `analysis.diagnostics.lp.least_core`: o valor de ε do least-core, as coalizões que o determinam e informações do solver.

## `analysis.bundle`: resumo para jogos grandes

Quando `n>max_players`, `build_analysis` inclui um resumo do jogo no lugar da geometria:

- `analysis.bundle.game_summary`: dados gerais, como `n_players`, `vN`, `essential` e `provided_coalitions`;
- `analysis.bundle.notes`: observações sobre como interpretar os limites;
- `analysis.bundle.meta`: como o resumo foi gerado.

Se, além disso, `n<=bundle_max_players` e todos os valores `v(S)` forem conhecidos, o resumo pode conter tabelas:

- `analysis.bundle.tables.players`: números que descrevem cada jogador;
- `analysis.bundle.tables.power_indices`: índices de poder, apenas para jogos simples;
- `analysis.bundle.tables.tau_vectors`: pagamentos de utopia e direitos mínimos;
- `analysis.bundle.tables.approx_solutions.shapley`: estimativa do valor de Shapley por amostragem, com o erro padrão em `stderr`.
