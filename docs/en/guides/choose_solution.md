# Choosing a solution

Start from the question you want to answer.

| Question | Use | Needs |
|---|---|---|
| What is a fair split based on contributions? | `shapley_value` | - |
| Which splits does no coalition want to leave? | `Core` | - |
| The core is empty: what comes closest? | `LeastCore` | LP |
| Which single split minimizes the worst complaints? | `nucleolus` | LP |
| Same, but also counting what coalitions can block? | `modiclus` | LP |
| A compromise between best case and guaranteed minimum? | `tau_value` | quasi-balanced game |
| Equal incentive to break up the grand coalition? | `gately_point` | see below |
| Who has voting power? | `shapley_shubik_index`, `banzhaf_index` | simple game |

## Points to keep in mind

- The Shapley value always exists but may lie outside the core.
- The nucleolus lies in the core whenever the core is nonempty.
- `tau_value` and `gately_point` raise `InvalidGameError` when the solution is not defined for
  the game, instead of returning a meaningless vector.
- For many players, prefer sampled estimates: see [Working with large games](large_games.md).
- LP methods need a solver: see [Linear programming](lp_backends.md).
