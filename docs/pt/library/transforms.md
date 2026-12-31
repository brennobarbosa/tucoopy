# Transformações

As funções de `tucoopy.transforms` reescrevem um jogo em outra representação ou constroem um novo jogo a partir dele. Os conceitos estão explicados em [Decomposição e transformações](../theory/transforms.md).

## Decomposições

- [`mobius_transform`, `inverse_mobius_transform`](../reference/transforms/mobius.md): transformada de Möbius e sua inversa
- [`harsanyi_dividends`](../reference/transforms/harsanyi.md): dividendos de Harsanyi

## Álgebra

- [`scale_game`, `shift_game`, `affine_game`](../reference/transforms/algebra.md): mudam a escala dos valores ou somam constantes
- [`add_games`, `sub_games`](../reference/transforms/combine.md): somam ou subtraem dois jogos

## Jogos derivados

- [`dual_game`, `subgame`, `restrict_to_players`](../reference/transforms/derived.md): jogo dual e jogos com parte dos jogadores
- [`myerson_restriction`](../reference/transforms/communication.md): jogo em que um grafo limita a cooperação
