# API pública

Esta página define a parte da biblioteca em que você pode confiar ao escrever seu código. Os nomes e caminhos listados aqui devem permanecer estáveis, e o que não está documentado pode mudar com mais liberdade, especialmente durante a série `0.x`.

## De onde importar

O pacote principal, `tucoopy`, é pequeno e serve como porta de entrada. A biblioteca completa está nos subpacotes, e recomendamos importar diretamente deles:

```py
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.solutions import shapley_value, nucleolus
from tucoopy.geometry import Core, EpsilonCore, LeastCore
from tucoopy.power import banzhaf_index, shapley_shubik_index
```

## Pacote principal

Por conveniência, alguns nomes de uso frequente também podem ser importados diretamente de `tucoopy`:

- `Game`
- `mask_from_players`
- `glove_game`, `weighted_voting_game`
- `Core`
- `shapley_value`
- `nucleolus`, que precisa de um backend de programação linear quando é chamado

## Subpacotes

- `tucoopy.base`: coalizões, jogos, configuração, tipos e exceções
- `tucoopy.games`: geradores de jogos clássicos
- `tucoopy.solutions`: soluções que devolvem uma única alocação
- `tucoopy.geometry`: conjuntos de alocações, como o núcleo e o least-core
- `tucoopy.diagnostics`: verificações e explicações sobre conjuntos e alocações
- `tucoopy.properties`: verificação de propriedades dos jogos
- `tucoopy.power`: índices de poder para votações e outros jogos simples
- `tucoopy.transforms`: transformações e outras representações
- `tucoopy.io`: especificações em JSON e seus esquemas
- `tucoopy.viz`: gráficos com Matplotlib
- `tucoopy.backends`: adaptadores para dependências opcionais

A lista completa de nomes está no [mapa da API](../library/api.md).

## O que ainda é experimental

Enquanto o projeto estiver na série `0.x`, as seguintes partes estão mais sujeitas a mudanças:

- os detalhes dos diagnósticos, como campos adicionais e estruturas internas;
- a implementação dos métodos de programação linear e as informações detalhadas do solver;
- algumas funções de visualização e de amostragem.

Para que um recurso experimental passe a ser considerado estável, ele deve ter uma docstring completa, no estilo NumPy, ter testes unitários e ser incluído nesta página.
