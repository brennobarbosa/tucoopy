# Jogos geradores

`tucoopy.games` constrói jogos clássicos a partir de poucos parâmetros.

## Votação e mercados

- [`glove_game`](../reference/games/glove.md): luvas esquerdas e direitas só valem em pares
- [`weighted_voting_game`](../reference/games/weighted_voting.md): a coalizão vence quando seus pesos atingem a cota
- [`apex_game`](../reference/games/apex.md): um jogador forte contra vários fracos
- [`market_game`](../reference/games/market.md): trocas entre compradores e vendedores
- [`assignment_game`](../reference/games/assignment.md): melhor emparelhamento entre dois lados

## Divisão de custos e recursos

- [`airport_game`](../reference/games/airport.md): usuários de uma instalação com necessidades diferentes
- [`bankruptcy_game`](../reference/games/bankruptcy.md): um patrimônio menor que a soma das dívidas
- [`cost_sharing_game`](../reference/games/cost_sharing.md): divisão de custos em geral
- [`savings_game`](../reference/games/savings.md): economia obtida ao cooperar
- [`mst_game`](../reference/games/mst.md): árvore geradora mínima
- [`flow_game`](../reference/games/flow.md): fluxo máximo, com arestas pertencentes aos jogadores
- [`production_game`](../reference/games/production.md): produção conjunta

## Blocos básicos

- [`additive_game`](../reference/games/additive.md): sem ganho por cooperar
- [`unanimity_game`](../reference/games/unanimity.md): só há valor quando uma dada coalizão está presente
