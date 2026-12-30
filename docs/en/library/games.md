# Game generators

`tucoopy.games` builds classic games from a few parameters.

## Voting and markets

- [`glove_game`](../reference/games/glove.md): left and right gloves are worth something only in pairs
- [`weighted_voting_game`](../reference/games/weighted_voting.md): a coalition wins when its weights reach the quota
- [`apex_game`](../reference/games/apex.md): one strong player against many weak ones
- [`market_game`](../reference/games/market.md): trade between buyers and sellers
- [`assignment_game`](../reference/games/assignment.md): best matching between two sides

## Sharing costs and resources

- [`airport_game`](../reference/games/airport.md): users of one facility with different needs
- [`bankruptcy_game`](../reference/games/bankruptcy.md): an estate too small for all the claims
- [`cost_sharing_game`](../reference/games/cost_sharing.md): general cost sharing
- [`savings_game`](../reference/games/savings.md): savings obtained by cooperating
- [`mst_game`](../reference/games/mst.md): minimum spanning tree
- [`flow_game`](../reference/games/flow.md): maximum flow, with edges owned by players
- [`production_game`](../reference/games/production.md): joint production

## Building blocks

- [`additive_game`](../reference/games/additive.md): no gain from cooperation
- [`unanimity_game`](../reference/games/unanimity.md): value appears only when a given coalition is present
