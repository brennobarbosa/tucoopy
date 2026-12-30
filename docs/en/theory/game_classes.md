# Game properties

Some solution concepts are only guaranteed to behave well on certain classes of games.
`tucoopy.properties` provides recognizers for the most common ones.

| Property | Condition | Function |
|---|---|---|
| Monotone | $S \subseteq T \Rightarrow v(S) \le v(T)$ | `is_monotone` |
| Superadditive | $v(S \cup T) \ge v(S) + v(T)$ for disjoint $S, T$ | `is_superadditive` |
| Convex | $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ | `is_convex` |
| Essential | $v(N) > \sum_i v(\{i\})$ | `is_essential` |
| Balanced | the core is nonempty (Bondareva-Shapley) | `balancedness_check` |
| Simple | $v(S) \in \{0, 1\}$ | `is_simple_game` |

## How they relate

- Every convex game is superadditive.
- Every convex game is balanced, and its Shapley value lies in the core.
- A superadditive game may still have an empty core.

## Example

```python
from tucoopy import Game
from tucoopy.properties import is_convex, is_superadditive

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0, (0, 1, 2): 3.0},
)
print(is_superadditive(g), is_convex(g))  # True True
```

Most checks enumerate pairs of coalitions, so they accept a `max_players` limit.
`balancedness_check` solves a linear program and needs an LP backend.
