# Transforms

`tucoopy.transforms` changes the representation of a game or derives a new one. The ideas are in [Decompositions and transforms](../theory/transforms.md).

## Decompositions

- [`mobius_transform`, `inverse_mobius_transform`](../reference/transforms/mobius.md)
- [`harsanyi_dividends`](../reference/transforms/harsanyi.md)

## Algebra

- [`scale_game`, `shift_game`, `affine_game`](../reference/transforms/algebra.md)
- [`add_games`, `sub_games`](../reference/transforms/combine.md)

## Derived games

- [`dual_game`, `subgame`, `restrict_to_players`](../reference/transforms/derived.md)
- [`myerson_restriction`](../reference/transforms/communication.md): cooperation limited by a graph
