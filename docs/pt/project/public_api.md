# API pública (contrato mínimo)

Este documento define o **contrato público mínimo** do `tucoopy` (Python).
Ele existe para reduzir retrabalho: os imports listados aqui devem permanecer estáveis.

## Regra geral

- O top-level `tucoopy` é **pequeno** e serve como "porta de entrada".
- A superfície completa vive nos subpacotes (`tucoopy.geometry`, `tucoopy.solutions`, etc.).
- Se algo não estiver documentado aqui, pode mudar com mais liberdade (especialmente no `0.x`).

## Imports canônicos (estáveis)

Recomendado para usuários:

```py
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.solutions import shapley_value, nucleolus
from tucoopy.geometry import Core, EpsilonCore, LeastCore
from tucoopy.power import banzhaf_index, shapley_shubik_index
```

## Top-level (`tucoopy`)

O top-level deve expor apenas alguns itens de alto nível (conveniência).
O restante deve ser importado dos subpacotes.

Itens expostos atualmente:

- `Game`
- `mask_from_players`
- `glove_game`, `weighted_voting_game`
- `Core`
- `shapley_value`
- `nucleolus` (requer backend de LP quando chamado)

## Subpacotes (source of truth)

- `tucoopy.base`: primitivas (coalizões, jogos, config, types/exceptions)
- `tucoopy.games`: geradores de jogos clássicos
- `tucoopy.solutions`: soluções pontuais (vetor payoff)
- `tucoopy.geometry`: conjuntos/poliedros (core, least-core, etc.)
- `tucoopy.diagnostics`: checks e explicações (por set e por alocação)
- `tucoopy.power`: índices de poder para jogos simples/votação
- `tucoopy.transforms`: transformações e representações
- `tucoopy.io`: especificações JSON e schema
- `tucoopy.backends`: adaptadores para dependências opcionais

## O que é experimental?

Enquanto o projeto estiver no `0.x`, consideramos mais sujeito a mudanca:

- detalhes de diagnósticos (campos adicionais, estruturas internas);
- implementações de LP e explicações detalhadas do solver;
- algumas utilidades de visualização e sampling.

Quando um recurso migrar de "experimental" para "estável", ele deve:

- ter docstring completa (Numpy style),
- ter testes unitários,
- entrar neste documento.

