# Decompositions and transforms

The games on a player set $N$ form a vector space of dimension $2^n - 1$, with one coordinate per non-empty coalition. A good basis for this space simplifies several proofs, including the uniqueness of the [Shapley value](shapley_value.md).

---

## Unanimity games

!!! note "Definition"
    For $\emptyset \ne T \subseteq N$, the **unanimity game** $u_T$ is

    $$
    u_T(S) = \begin{cases} 1 & \text{if } T \subseteq S, \\ 0 & \text{otherwise.} \end{cases}
    $$

Value appears only when **all** members of $T$ are present.

!!! abstract "Theorem"
    Unanimity games form a basis. Every game can be written in exactly one way as

    $$
    v = \sum_{\emptyset \ne T \subseteq N} d(T)\, u_T,
    \qquad
    d(T) = \sum_{S \subseteq T} (-1)^{\lvert T\rvert-\lvert S\rvert}\, v(S).
    $$

??? note "Proof"
    There are $2^n - 1$ of these games in a space of that dimension, so it is enough to show that they are linearly independent. Suppose $\sum_T c_T u_T = 0$ with some $c_T \ne 0$, and choose $T_0$ minimal among the coalitions with a nonzero coefficient. Evaluated at $T_0$, only the $T \subseteq T_0$ contribute, and among them only $T_0$ has a nonzero coefficient. Hence $c_{T_0} = 0$, a contradiction.

    For the formula, evaluate the decomposition at $S$: $v(S) = \sum_{T \subseteq S} d(T)$. Möbius inversion of this relation gives the expression for $d(T)$. $\blacksquare$

---

## Harsanyi dividends

The coefficients $d(T)$ are the **Harsanyi dividends**. They measure the value that arises in $T$ and that no subgroup of $T$ explains:

$$
d(T) = v(T) - \sum_{\emptyset \ne S \subsetneq T} d(S).
$$

In the [pipeline example](tu_games.md), single players are worth 0. So

$$
d(\{1,2\}) = 80, \quad d(\{1,3\}) = 60, \quad d(\{2,3\}) = 70, \quad
d(N) = 100 - (80+60+70) = -110.
$$

The negative dividend of the grand coalition says that the pairs, taken together, promise more than there is. The Shapley value splits each dividend equally among the members:

$$
\varphi_i(v) = \sum_{T \ni i} \frac{d(T)}{\lvert T\rvert},
\qquad
\varphi_1 = \frac{80}{2} + \frac{60}{2} - \frac{110}{3} = \frac{100}{3}.
$$

```python
from tucoopy import Game
from tucoopy.solutions import shapley_value
from tucoopy.transforms import harsanyi_dividends

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0,): 0.0, (1,): 0.0, (2,): 0.0,
            (0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
d = harsanyi_dividends(pipeline)
print(d[0b011], d[0b101], d[0b110], d[0b111])  # 80.0 60.0 70.0 -110.0
print([round(xi, 2) for xi in shapley_value(pipeline)])  # [33.33, 38.33, 28.33]
```

---

## The dual game

!!! note "Definition"
    The **dual** of $v$ is $v^*(S) = v(N) - v(N \setminus S)$.

While $v(S)$ is what $S$ secures on its own, $v^*(S)$ is what is left for $S$ after everyone else gets what they can secure. It is how much $S$ can **prevent** the others from obtaining.

- The dual of the dual is the original game: $v^{**} = v$.
- An efficient allocation is in the core of $v$ if and only if $x(S) \le v^*(S)$ for every $S$. The core thus has a floor ($v$) and a ceiling ($v^*$).
- The Shapley value is the same in both games.

??? note "Proof of the last two items"
    If $x(N) = v(N)$, then $x(N \setminus S) \ge v(N \setminus S)$ is equivalent to $x(S) \le v(N) - v(N \setminus S) = v^*(S)$. Running over all coalitions, the two families of constraints are the same.

    For Shapley, the contribution of $i$ in the dual when joining $S$ is $v(N \setminus S) - v(N \setminus (S \cup \{i\}))$, which is its contribution in $v$ when joining $N \setminus (S \cup \{i\})$. Reversing the order of arrival maps one to the other, and the average over all orders does not change. $\blacksquare$

The [modiclus](nucleolus.md#variants) uses $v$ and $v^*$ at the same time.

---

## Subgames

The **subgame** on $S$ keeps only the coalitions contained in $S$. It describes a situation in which the other players never existed. Compare it with the [reduced game](reduced_games.md), in which the others leave **after** receiving their share.

---

## Restricted cooperation: Myerson

Not everyone can talk to everyone. Given a communication graph $g$ on the players, the **Myerson restriction** gives a coalition the sum of the values of its connected components:

$$
v^g(S) = \sum_{C \in S/g} v(C).
$$

The **Myerson value** is the Shapley value of $v^g$. In the pipeline, suppose companies 1 and 3 can only communicate through company 2:

```python
from tucoopy.solutions import myerson_value

x = myerson_value(pipeline, edges=[(0, 1), (1, 2)]).x
print([round(xi, 2) for xi in x])  # [23.33, 58.33, 18.33]
```

Company 2 goes from 38.33 to 58.33. Nothing changed in what it produces: what went up is the value of its position as an intermediary.

See [the library page](../library/transforms.md) for the modules.
