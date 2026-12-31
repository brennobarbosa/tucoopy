# Games with structure

A game with 40 players has about one trillion coalitions, and no computer goes through all of them. In practice, though, nobody lists a trillion values: the game comes from a rule and a few numbers. The functions of `tucoopy.structured` receive these numbers directly.

| Game | Data | Shapley value | Nucleolus |
|---|---|---|---|
| [Airport](../reference/structured/airport.md) | cost of each player | `airport_shapley` | `airport_nucleolus` |
| [Bankruptcy](../reference/structured/bankruptcy.md) | claims and estate | `bankruptcy_shapley` (integers) | `bankruptcy_nucleolus` |
| [Rules](../reference/structured/rules.md) | who must be in, who must be out, and the value | `rules_shapley` | – |
| [Weighted voting](../reference/power/shapley_shubik.md) | weights and quota (integers) | `shapley_shubik_index_weighted_voting` | – |

With 1,000 players, the airport functions and `bankruptcy_nucleolus` take about 1 ms on a desktop computer. The results are the same as with the full table: our tests compare both on small games.

## Example: a network

Four cities want to be connected. Each link brings a benefit if both ends take part:

```python
from tucoopy.structured import Rule, rules_shapley

links = [Rule([0, 1], 10), Rule([1, 2], 4), Rule([2, 3], 6), Rule([0, 3], 2)]
print(rules_shapley(4, links))  # [6.0, 7.0, 5.0, 4.0]
```

Each link is divided equally between its ends. To use any other function of the library with this game, build it with `rules_game(4, links)`. In that case the coalitions are listed again, so it is only suitable for games with few players.

## Which games can be written as rules?

All of them, but it only pays off when there are few rules. Besides networks, good candidates are projects that need certain partners, and benefits that disappear when a competitor joins (`absent`).
