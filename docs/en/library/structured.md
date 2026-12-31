# Games with structure

A game with 40 players has about one trillion coalitions, and no computer goes through all of them. In practice, though, nobody lists a trillion values: the game comes from a rule and a few numbers. The functions of `tucoopy.structured` receive these numbers directly.

| Game | Data | Shapley value | Nucleolus |
|---|---|---|---|
| [Airport](../reference/structured/airport.md) | cost of each player | `airport_shapley` | `airport_nucleolus` |
| [Bankruptcy](../reference/structured/bankruptcy.md) | claims and estate | `bankruptcy_shapley` (integers) | `bankruptcy_nucleolus` |
| [Tree](../reference/structured/tree.md) | network and cost of each section | `tree_shapley` | `tree_nucleolus` |
| [Rules](../reference/structured/rules.md) | who must be in, who must be out, and the value | `rules_shapley` | – |
| [Weighted voting](../reference/power/shapley_shubik.md) | weights and quota (integers) | `shapley_shubik_index_weighted_voting` | – |

With 1,000 players, the airport functions and `bankruptcy_nucleolus` take about 1 ms on a desktop computer. The results are the same as with the full table: our tests compare both on small games.

## Example: a water network

A pipe leaves the reservoir and reaches town 0. From there, one branch goes to town 1, and another goes to town 2 and continues to town 3. The sections cost 12, 3, 4 and 2. For each town, `parents` says which one comes before it, and `None` means the reservoir:

```python
from tucoopy.structured import tree_nucleolus, tree_shapley

parents = [None, 0, 0, 2]
costs = [12, 3, 4, 2]
print(tree_shapley(parents, costs))    # [3.0, 6.0, 5.0, 7.0]
print(tree_nucleolus(parents, costs))  # [4.0, 7.0, 4.0, 6.0]
```

Under the Shapley value, each section is divided equally among the towns that receive water through it. The first one serves all four, so each pays 3 for it. The nucleolus looks for the most balanced division: it makes the smallest contribution as large as possible, counting what each town pays and what each branch gives beyond its own cost.

If a node is only a junction, or if several players are at the same place, use `locations` to say where each player is. The same functions work for gas pipelines, power lines and irrigation channels, as long as there is only one path from the source to each player. The airport is the special case in which the network is a single line.

## Example: links between cities

Four cities want to be connected. Each link brings a benefit if both ends take part:

```python
from tucoopy.structured import Rule, rules_shapley

links = [Rule([0, 1], 10), Rule([1, 2], 4), Rule([2, 3], 6), Rule([0, 3], 2)]
print(rules_shapley(4, links))  # [6.0, 7.0, 5.0, 4.0]
```

Each link is divided equally between its ends. To use any other function of the library with this game, build it with `rules_game(4, links)`. In that case the coalitions are listed again, so it is only suitable for games with few players.

## Which games can be written as rules?

All of them, but it only pays off when there are few rules. Besides networks, good candidates are projects that need certain partners, and benefits that disappear when a competitor joins (`absent`).
