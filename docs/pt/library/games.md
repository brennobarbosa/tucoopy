# Geradores de jogos

O subpacote `tucoopy.games` constrói jogos clássicos a partir de poucos parâmetros. Todas as funções devolvem um jogo pronto para ser usado com qualquer método da biblioteca.

## Votação e mercados

- [`glove_game`](../reference/games/glove.md): luvas esquerdas e direitas, que só têm valor em pares
- [`weighted_voting_game`](../reference/games/weighted_voting.md): votação em que uma coalizão vence quando a soma de seus pesos atinge a cota
- [`apex_game`](../reference/games/apex.md): um jogador forte diante de vários jogadores fracos
- [`market_game`](../reference/games/market.md): trocas entre compradores e vendedores
- [`assignment_game`](../reference/games/assignment.md): formação de pares entre dois grupos, com o maior valor total possível

## Divisão de custos e recursos

- [`airport_game`](../reference/games/airport.md): custo de uma instalação compartilhada por usuários com necessidades diferentes
- [`bankruptcy_game`](../reference/games/bankruptcy.md): divisão de um patrimônio menor que a soma das dívidas
- [`cost_sharing_game`](../reference/games/cost_sharing.md): divisão de custos em geral
- [`savings_game`](../reference/games/savings.md): economia que cada grupo obtém ao cooperar
- [`mst_game`](../reference/games/mst.md): custo de conectar os jogadores por uma árvore geradora mínima
- [`flow_game`](../reference/games/flow.md): fluxo máximo em uma rede cujas arestas pertencem aos jogadores
- [`production_game`](../reference/games/production.md): produção conjunta com recursos dos jogadores

## Blocos básicos

- [`additive_game`](../reference/games/additive.md): cooperar não traz nenhum ganho
- [`unanimity_game`](../reference/games/unanimity.md): só há valor quando todos os membros de uma dada coalizão estão presentes
