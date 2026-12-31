# The Bondareva–Shapley theorem

[We saw](stability.md) that the core can be empty. Is there a test that decides this by looking only at $v$, without searching for an allocation? Bondareva (1963) and Shapley (1967) independently showed that there is.

---

## The idea: sharing time among coalitions

In the [pipeline example](tu_games.md), $v(\{1,2\})=80$, $v(\{1,3\})=60$, $v(\{2,3\})=70$, and $v(N)=100$.

Imagine that each company has one unit of time and devotes half of it to each of the two pairs it belongs to. Each pair then works half of the time, and total production is

$$
\tfrac12 \cdot 80 + \tfrac12 \cdot 60 + \tfrac12 \cdot 70 = 105 > 100.
$$

Working in pairs would yield more than the grand coalition. No division of 100 can satisfy every pair, and the core is empty.

---

## Balanced collections

!!! note "Definition"
    A collection $\mathcal{B}$ of non-empty coalitions is **balanced** if there are weights $\lambda_S > 0$, for $S \in \mathcal{B}$, such that

    $$
    \sum_{S \in \mathcal{B},\; S \ni i} \lambda_S = 1 \quad \text{for all } i \in N.
    $$

The weights are the shares of time, and the condition says that each player uses exactly all of their time. Every partition of $N$ is balanced, with weights equal to 1. In this sense, balanced collections are generalized partitions.

!!! abstract "Theorem (Bondareva–Shapley)"
    The core of $(N,v)$ is non-empty if and only if, for every balanced collection $\mathcal{B}$ with weights $(\lambda_S)$,

    $$
    \sum_{S \in \mathcal{B}} \lambda_S\, v(S) \le v(N).
    $$

??? note "Proof"
    **Necessity.** Let $x$ be in the core. Then

    $$
    \sum_{S \in \mathcal{B}} \lambda_S v(S) \le \sum_{S \in \mathcal{B}} \lambda_S x(S)
    = \sum_{i \in N} x_i \sum_{S \ni i} \lambda_S = x(N) = v(N).
    $$

    **Sufficiency.** Consider the linear program that looks for the smallest total able to satisfy every coalition:

    $$
    m = \min\; x(N) \quad \text{subject to} \quad x(S) \ge v(S) \ \text{ for all } S \ne \emptyset.
    $$

    It is feasible (take $x$ with large coordinates) and bounded (the constraint for $N$ gives $x(N) \ge v(N)$). By strong duality,

    $$
    m = \max\; \sum_{S \ne \emptyset} \lambda_S v(S) \quad \text{subject to} \quad \sum_{S \ni i} \lambda_S = 1 \ \forall i, \quad \lambda \ge 0.
    $$

    The coalitions with $\lambda_S > 0$ in a dual solution form a balanced collection, and the assumption gives $m \le v(N)$. Since also $m \ge v(N)$, equality holds. An optimal solution of the first problem is therefore efficient and satisfies every coalition: it is in the core. $\blacksquare$

---

## Minimal collections are enough

A balanced collection is **minimal** if no proper subcollection is balanced. Its weights are unique and correspond to the vertices of the dual problem, so testing these collections is enough. With three players there are six:

| Collection | Weights | Condition |
|---|---|---|
| $\{N\}$ | $1$ | trivial |
| $\{1\}, \{2\}, \{3\}$ | $1, 1, 1$ | $v(1)+v(2)+v(3) \le v(N)$ |
| $\{i\}, \{j,k\}$ (three cases) | $1, 1$ | $v(i) + v(jk) \le v(N)$ |
| $\{1,2\}, \{1,3\}, \{2,3\}$ | $\tfrac12, \tfrac12, \tfrac12$ | $v(12)+v(13)+v(23) \le 2v(N)$ |

In a superadditive game, only the last condition can fail. With four players there are already 42 collections, and the number grows very fast. In practice, one solves the linear program:

```python
from tucoopy import Game
from tucoopy.properties import balancedness_check

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
result = balancedness_check(pipeline)
print(result.core_nonempty, round(result.objective, 6))  # False 105.0
print({bin(S): round(w, 6) for S, w in result.weights.items()})
# {'0b11': 0.5, '0b101': 0.5, '0b110': 0.5}
```

`weights` is the **certificate**: the combination of coalitions that makes agreement impossible. Each key is a bit mask, and `0b11` stands for players 0 and 1. The value 105 also says how much the grand coalition would have to be worth for the core to stop being empty.

---

## Market games

Suppose each agent owns a bundle of goods and has a concave, continuous utility function measured in money. The value of $S$ is the most its members can obtain by redistributing their own bundles among themselves. The result is a **market game**.

!!! abstract "Theorem (Shapley–Shubik, 1969)"
    A game is a market game if and only if it is totally balanced, that is, if all its subgames have a non-empty core.

In particular, markets with concave utilities always have a non-empty core. The same holds for assignment games, in which buyers and sellers form pairs (Shapley and Shubik, 1971). A minimal example: two players own one left glove each, and a third owns the only right glove.

```python
from tucoopy.games import glove_game
from tucoopy.geometry import Core

gloves = glove_game([1, 1, 0], [0, 0, 1])
print([[round(xi, 6) + 0.0 for xi in x] for x in Core(gloves).vertices()])  # [[0.0, 0.0, 1.0]]
```

The core gives everything to the owner of the scarce good. This is stable, because the owners of left gloves compete with each other until the price falls to zero. Whether it is fair is another question: the [Shapley value](shapley_value.md) of the same game is $(1/6, 1/6, 2/3)$.
