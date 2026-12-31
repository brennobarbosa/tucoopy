# Game properties

Many theorems only hold for certain classes of games. This page defines the main ones, shows how they fit together, and names the matching recognizer in `tucoopy.properties`.

| Property | Condition | Function |
|---|---|---|
| Monotone | $S \subseteq T \Rightarrow v(S) \le v(T)$ | `is_monotone` |
| Superadditive | $v(S \cup T) \ge v(S) + v(T)$ for disjoint $S, T$ | `is_superadditive` |
| Convex | $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ | `is_convex` |
| Essential | $v(N) > \sum_i v(\{i\})$ | `is_essential` |
| Balanced | the core is non-empty | `balancedness_check` |
| Simple | $v(S) \in \{0, 1\}$ | `is_simple_game` |

---

## Superadditivity

!!! note "Definition"
    $(N,v)$ is **superadditive** if $v(S \cup T) \ge v(S) + v(T)$ whenever $S \cap T = \emptyset$.

Two separate groups never lose by joining, since at worst they keep doing what they already did. This is the assumption that justifies expecting the grand coalition to form.

Superadditivity does not guarantee stability. With three players, pairs worth 60, and $v(N)=80$, the game is superadditive and its [core is empty](stability.md).

---

## Convexity

!!! note "Definition"
    $(N,v)$ is **convex** if $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ for all $S, T \subseteq N$.

The definition is clearer in terms of marginal contributions: **the larger the group, the more a player's arrival is worth**.

!!! abstract "Proposition"
    $(N,v)$ is convex if and only if, for every player $i$ and all coalitions $S \subseteq T \subseteq N \setminus \{i\}$,

    $$
    v(S \cup \{i\}) - v(S) \;\le\; v(T \cup \{i\}) - v(T).
    $$

??? note "Proof"
    ($\Rightarrow$) Apply the definition to the coalitions $S \cup \{i\}$ and $T$. Their union is $T \cup \{i\}$ and their intersection is $S$, so $v(T \cup \{i\}) + v(S) \ge v(S \cup \{i\}) + v(T)$.

    ($\Leftarrow$) Let $S, T$ be arbitrary and $S \setminus T = \{i_1, \dots, i_k\}$. Add these players one by one to $S \cap T$ and to $T$. At each step, the contribution of $i_j$ to the group that started from $T$ is at least its contribution to the group that started from $S \cap T$, because the latter is contained in the former. Adding up the $k$ steps,

    $$
    v(S \cup T) - v(T) \;\ge\; v(S) - v(S \cap T). \qquad \blacksquare
    $$

Convex games are the best-behaved games in the theory and have [their own page](convex_games.md).

---

## Strategic equivalence

Changing the currency, or giving each player a fixed amount in advance, should not change the analysis.

!!! note "Definition"
    $(N,v)$ and $(N,w)$ are **strategically equivalent** if there are $\alpha > 0$ and $b \in \mathbb{R}^N$ such that

    $$
    w(S) = \alpha\, v(S) + b(S) \quad \text{for all } S \subseteq N.
    $$

Taking $\alpha = 1$ and $b_i = -v(\{i\})$, every game is equivalent to a **0-normalized** game, in which each player alone is worth zero. Superadditivity, convexity, and balancedness are preserved. Monotonicity is not: a very negative $b_i$ destroys it.

If a game is superadditive and **not** essential, then it is additive: $v(S) = \sum_{i \in S} v(\{i\})$. There is no gain to share, and the imputation set is a single point.

---

## How the classes fit together

A game is **totally balanced** if all its subgames have a non-empty core. It is **exact** if, for every coalition $S$, some $x$ in the core has $x(S) = v(S)$.

$$
\text{convex} \;\Rightarrow\; \text{exact} \;\Rightarrow\; \text{totally balanced} \;\Rightarrow\;
\begin{cases} \text{balanced} \\ \text{superadditive} \end{cases}
$$

??? note "Why these implications hold"
    - **Convex ⇒ exact.** In a convex game, the marginal vector of an order that starts with the members of $S$ lies in the core and pays exactly $v(S)$ to $S$. See [Convex games](convex_games.md).
    - **Exact ⇒ totally balanced.** Given $S$, take $x$ in the core with $x(S)=v(S)$. The restriction of $x$ to $S$ is efficient in the subgame and satisfies $x(T) \ge v(T)$ for $T \subseteq S$.
    - **Totally balanced ⇒ superadditive.** Let $S,T$ be disjoint and $x$ in the core of the subgame on $S \cup T$. Then $v(S \cup T) = x(S) + x(T) \ge v(S) + v(T)$.
    - **Totally balanced ⇒ balanced.** Take the subgame on $N$.

Balanced and superadditive are independent of each other:

- Pairs worth 60 and $v(N)=80$: superadditive but not balanced.
- $v(\{1\})=v(\{2\})=1$, $v(N)=10$, and every other coalition worth 0: balanced but not superadditive, since 1 and 2 lose by joining.

```python
from tucoopy import Game
from tucoopy.properties import balancedness_check, is_convex, is_superadditive

pairs = {(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0}
games = {
    "total 80": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 80.0}),
    "total 100": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 100.0}),
    "total 120": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 120.0}),
    "singles": Game.from_coalitions(n_players=3, values={(0,): 1.0, (1,): 1.0, (0, 1, 2): 10.0}),
}
for name, g in games.items():
    print(name, is_superadditive(g), balancedness_check(g).core_nonempty, is_convex(g))
# total 80 True False False
# total 100 True True False
# total 120 True True True
# singles False True False
```

Most checks enumerate pairs of coalitions and therefore take a `max_players` limit.
`balancedness_check` solves a linear program and needs an LP backend.
