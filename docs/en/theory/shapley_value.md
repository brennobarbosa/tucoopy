# The Shapley value

> How much is a player's arrival worth, on average?

---

## Definition

Imagine the players entering a room in random order, with all $n!$ orders equally likely. Each one receives what they add to those already there.

!!! note "Definition"
    The **Shapley value** of player $i$ is

    $$
    \varphi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{\lvert S\rvert!\,(n-\lvert S\rvert-1)!}{n!}\,\bigl(v(S \cup \{i\}) - v(S)\bigr).
    $$

The weight of $S$ is the probability that exactly the members of $S$ arrive before $i$: there are $\lvert S\rvert!$ ways to order those who arrived and $(n-\lvert S\rvert-1)!$ ways to order those still to come.

---

## By hand

In the [pipeline](tu_games.md), $v(\{1,2\})=80$, $v(\{1,3\})=60$, $v(\{2,3\})=70$, $v(N)=100$:

| Order | Company 1 | Company 2 | Company 3 |
|---|---|---|---|
| 1, 2, 3 | 0 | 80 | 20 |
| 1, 3, 2 | 0 | 40 | 60 |
| 2, 1, 3 | 80 | 0 | 20 |
| 2, 3, 1 | 30 | 0 | 70 |
| 3, 1, 2 | 60 | 40 | 0 |
| 3, 2, 1 | 30 | 70 | 0 |
| **Average** | **33.33** | **38.33** | **28.33** |

Each row adds up to 100, so the average does too: the value is efficient. Company 2 leads because it belongs to the two most valuable pairs.

The drawing builds the same table, one arrival at a time:

<div
  data-drawing="shapley"
  data-python-game="pipeline"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 80, "13": 60, "23": 70, "123": 100}}'
></div>

```python
from tucoopy import Game
from tucoopy.solutions import shapley_value

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
print([round(xi, 2) for xi in shapley_value(pipeline)])  # [33.33, 38.33, 28.33]
```

---

## Shapley's characterization

!!! abstract "Theorem (Shapley, 1953)"
    The Shapley value is the only single-valued solution, defined on all games with player set $N$, that satisfies **efficiency**, **symmetry**, **null player**, and **additivity**.

??? note "Proof"
    **The value satisfies the axioms.** Efficiency was shown above. A null player has only zero marginal contributions. If $i$ and $j$ are symmetric, swapping their positions in each order maps one's contribution to the other's. Additivity holds because the formula is linear in $v$.

    **Uniqueness.** Let $\sigma$ be a solution with the four axioms. First consider the game $c\,u_T$, where $u_T$ is the [unanimity game](transforms.md) and $c \in \mathbb{R}$. Players outside $T$ are null and receive 0. Members of $T$ are symmetric and receive the same. By efficiency,

    $$
    \sigma_i(c\,u_T) = \begin{cases} c/\lvert T\rvert & i \in T, \\ 0 & i \notin T. \end{cases}
    $$

    Every game can be written in exactly one way as $v = \sum_T d(T)\,u_T$. By additivity, $\sigma_i(v) = \sum_{T \ni i} d(T)/\lvert T\rvert$. The axioms determine $\sigma$ completely and, since $\varphi$ also satisfies them, $\sigma = \varphi$. $\blacksquare$

The proof gives us a second formula: each dividend $d(T)$ is split equally among the members of $T$.

None of the four axioms is redundant. Dropping one lets in another solution:

| Without | Also satisfies the other three |
|---|---|
| Efficiency | Banzhaf value |
| Symmetry | the marginal vector of a fixed order |
| Null player | equal division $v(N)/n$ |
| Additivity | prenucleolus |

---

## Other roads to the same value

**Monotonicity (Young, 1985).** Suppose all marginal contributions of $i$ in $v$ are at least as large as in $w$. It is reasonable to require that $i$ does not receive less in $v$. The Shapley value is the only single-valued solution with this property, efficiency, and symmetry, with no need for additivity.

**Balanced contributions (Myerson, 1980).** Write $v_{-j}$ for the subgame without $j$. For all $i$ and $j$,

$$
\varphi_i(v) - \varphi_i(v_{-j}) = \varphi_j(v) - \varphi_j(v_{-i}).
$$

What $i$ loses if $j$ leaves equals what $j$ loses if $i$ leaves. Together with efficiency, this equality determines the value.

**Potential (Hart and Mas-Colell, 1989).** There is exactly one function $P$ from games to numbers, with $P(\emptyset) = 0$, whose variations add up to exactly $v(N)$:

$$
\sum_{i \in N} \bigl(P(N,v) - P(N \setminus \{i\}, v)\bigr) = v(N),
\qquad
\varphi_i(v) = P(N,v) - P(N \setminus \{i\}, v).
$$

In terms of dividends, $P(N,v) = \sum_{T} d(T)/\lvert T\rvert$.

---

## Shapley and the core

The Shapley value does not always belong to the core, even when the core is non-empty. In the [glove game](balancedness.md#market-games), the core is $\{(0,0,1)\}$, but the value is $(1/6, 1/6, 2/3)$. It rewards the owners of left gloves because their contribution is sometimes decisive, even though competition leaves them without bargaining power.

In [convex games](convex_games.md) the conflict disappears, and the value is always in the core.

---

## Explaining a machine learning model

A model estimates the price of houses. Its average answer is 300 thousand, and for one house it answered 400 thousand. How much of the difference comes from the size, from the location, and from the age?

This is a game. The players are the features, and $v(S)$ is how much the average answer changes when the model knows only the features in $S$. Suppose that the values are these:

<div
  data-drawing="shapley"
  data-python-game="house"
  data-game='{"players": ["Size", "Location", "Age"], "v": {"Size": 40, "Location": 30, "Size,Location": 90, "Size,Age": 50, "Location,Age": 40, "Size,Location,Age": 100}}'
></div>

```python
house = Game.from_coalitions(
    n_players=3,
    values={(0,): 40.0, (1,): 30.0, (0, 1): 90.0, (0, 2): 50.0, (1, 2): 40.0, (0, 1, 2): 100.0},
    player_labels=["Size", "Location", "Age"],
)
print([round(xi, 2) for xi in shapley_value(house)])  # [51.67, 41.67, 6.67]
```

The size explains about 52 thousand, the location 42 thousand, and the age 7 thousand. By efficiency, the parts add up to exactly the difference of 100. The age has no effect alone, but it receives something because it matters together with the others.

Štrumbelj and Kononenko (2010) proposed this use of the Shapley value, and Lundberg and Lee (2017) made it popular with the name **SHAP**. Two cautions:

- With many features, there are too many coalitions, and practical methods use approximations or the structure of the model.
- The result explains **the model**, not the world. It also depends on what "not knowing" a feature means, especially when the features are correlated.

---

## Variants

| Variant | What changes | Function |
|---|---|---|
| Weighted Shapley | players with different weights | `weighted_shapley_value` |
| Banzhaf | every coalition of the others weighs the same | `banzhaf_value` |
| Semivalues | the weight depends only on coalition size | `semivalue` |
| Owen | players organized in unions | `owen_value` |
| Myerson | communication limited by a graph | `myerson_value` |

The exact computation goes through all $2^n$ coalitions. For many players, `shapley_value_sample` draws random orders and also returns the standard error. See [Working with large games](../guides/large_games.md).
