# Solution concepts (overview)

A solution concept picks one allocation, or a set of them, according to some idea of fairness or stability. This page gives the idea behind each one. For a practical guide, see [Choosing a solution](../guides/choose_solution.md).

## Shapley value

!!! note "Definition"
    The average marginal contribution of player $i$ over all orders of arrival:

    $$\varphi_i(v) = \sum_{S \subseteq N\setminus\{i\}} \frac{|S|!(n-|S|-1)!}{n!}\,\bigl(v(S\cup\{i\})-v(S)\bigr).$$

It always exists and is always efficient, but it may lie outside the core.

Axioms, proof, and an example by hand: [The Shapley value](shapley_value.md).

## Banzhaf value

Also an average of marginal contributions, but every coalition of the other players counts the same:

$$\beta_i(v) = \frac{1}{2^{n-1}} \sum_{S \subseteq N\setminus\{i\}} \bigl(v(S\cup\{i\})-v(S)\bigr).$$

In general it does not add up to $v(N)$. The normalized version is rescaled so that it does.

## Nucleolus

The excess $e(S,x) = v(S) - x(S)$ measures the complaint of coalition $S$. The nucleolus sorts all complaints from largest to smallest and picks the imputation for which that list is lexicographically smallest.

- It is unique whenever the imputation set is non-empty.
- It lies in the core whenever the core is non-empty.
- It always lies in the kernel and in the bargaining set.

The **prenucleolus** drops individual rationality. The **modiclus** also considers what each coalition can block, by comparing the complaints of all pairs of coalitions.

Proofs, a step-by-step computation, and the Talmud problem: [The nucleolus](nucleolus.md). The modiclus has [its own page](modiclus.md).

## Kernel and bargaining set

Both look at pairs of players.

- **Kernel**: player $i$'s strongest threat against $j$ is the largest excess of a coalition containing $i$ but not $j$. In the kernel, threats balance, unless the player being threatened already gets only their individual value.
- **Bargaining set**: $i$ objects to $j$ by proposing a better deal without $j$. An allocation belongs to the set if $j$ can answer every such objection.

$$\text{nucleolus} \in \text{kernel} \subseteq \text{bargaining set}$$

Full definitions and examples: [Bargaining set and kernel](bargaining_set.md).

## Tau value and Gately point

Both use the utopia payoff $M_i = v(N) - v(N\setminus\{i\})$, what is lost when $i$ leaves.

- **Tau value**: the efficient point on the segment between the minimal rights and the utopia payoffs. Defined for quasi-balanced games.
- **Gately point**: gives everyone the same ratio between what the others would lose and what the player would lose by leaving.

## One game, several answers

```python
from tucoopy import Game
from tucoopy.solutions import gately_point, nucleolus, shapley_value, tau_value

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)

for name, x in [
    ("Shapley", shapley_value(g)),
    ("Nucleolus", nucleolus(g).x),
    ("Tau", tau_value(g)),
    ("Gately", gately_point(g).x),
]:
    print(name, [round(xi, 2) for xi in x])
# Shapley [43.33, 33.33, 23.33]
# Nucleolus [50.0, 30.0, 20.0]
# Tau [44.44, 33.33, 22.22]
# Gately [44.44, 33.33, 22.22]
```

All of them favor player 0, who belongs to the most valuable pairs, but not to the same degree. Tau and Gately happen to coincide in this game; in general they do not.

To see which principles each one respects, check the table in [Solutions and axioms](axioms.md#who-satisfies-what).
