# Simple games and weighted voting

In a vote, what matters is whether a group can pass a proposal or not. A **simple game** records exactly that.

!!! note "Definition"
    A **simple game** satisfies $v(S) \in \{0,1\}$ for every coalition $S$. If $v(S)=1$, $S$ is **winning**; if $v(S)=0$, it is **losing**.

On this page we also assume that the game is **monotone** (adding members never turns a win into a loss) and that $v(N)=1$. The library only requires the values 0 and 1 before computing [power indices](power.md).

---

## Minimal winning coalitions

A winning coalition is **minimal** if it loses when any member is removed. In a monotone game, the list of minimal ones says everything: a coalition wins if and only if it contains one of them.

| Term | Meaning |
|---|---|
| Proper | if $S$ wins, $N \setminus S$ loses |
| Strong | if $S$ loses, $N \setminus S$ wins |
| **Veto** player | belongs to every winning coalition |
| **Dictator** | $\{i\}$ wins, and every winning coalition contains $i$ |
| **Null** player | belongs to no minimal winning coalition |

A proper game never passes two contradictory proposals. A strong game never deadlocks.

---

## Weighted voting

!!! note "Definition"
    Given weights $w_i \ge 0$ and a quota $q > 0$, the game $[q;\, w_1, \dots, w_n]$ has

    $$
    v(S) = 1 \iff \sum_{i \in S} w_i \ge q.
    $$

Weights are only a representation. $[51;\, 50, 49, 1]$ and $[3;\, 2, 1, 1]$ are the **same game**, with minimal winning coalitions $\{1,2\}$ and $\{1,3\}$. Player 1 has a veto, and the player with 49 votes is worth as much as the one with 1 vote.

### Not every simple game is weighted

With four players, let $\{1,2\}$ and $\{3,4\}$ be the minimal winning coalitions. If weights and a quota existed,

$$
w_1 + w_2 \ge q, \quad w_3 + w_4 \ge q
\quad\Rightarrow\quad
w_1 + w_2 + w_3 + w_4 \ge 2q.
$$

But $\{1,3\}$ and $\{2,4\}$ lose, which forces the same sum to be less than $2q$. Contradiction.

The idea is general. Starting from a list of winning coalitions, trading players among them can never make all of them losing. Taylor and Zwicker (1992) showed that this condition characterizes weighted games.

```python
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.properties import find_integer_weighted_voting_representation, is_weighted_voting_game

g = weighted_voting_game([50, 49, 1], quota=51)
print(find_integer_weighted_voting_representation(g))  # ([2, 1, 1], 3)

blocks = Game.from_value_function(
    n_players=4, value_fn=lambda S: float({0, 1} <= set(S) or {2, 3} <= set(S))
)
print(is_weighted_voting_game(blocks))  # False
```

The search is bounded by `max_weight`. A negative result means that there is no representation with integer weights up to that bound; in the example above, the argument proves that there is none at all.

---

## The core is veto power

!!! abstract "Theorem"
    Let $V$ be the set of veto players of a simple game with $v(N)=1$. The core is non-empty if and only if $V \ne \emptyset$. In that case,

    $$
    C(v) = \{x \in \mathbb{R}^n : x \ge 0,\; x(V) = 1,\; x_i = 0 \text{ for } i \notin V\}.
    $$

??? note "Proof"
    Let $x$ be in the core. Since $v(\{i\}) \ge 0$, we have $x \ge 0$. If $i$ has no veto, there is a winning coalition $S$ without $i$, and $1 = x(N) \ge x(S) + x_i \ge 1 + x_i$. Hence $x_i = 0$. If nobody had a veto, we would get $x = 0$, contradicting $x(N) = 1$.

    Conversely, let $x$ belong to the set above. Every winning coalition contains $V$, so $x(S) \ge x(V) = 1 = v(S)$. Losing coalitions only require $x(S) \ge 0$. $\blacksquare$

In simple majority with three players nobody has a veto, and the core is empty: any agreement can be undone by a new majority. The theorem also shows the limits of the core here. It sees vetoes, but does not distinguish degrees of influence. That is what [power indices](power.md) are for.
