# The modiclus

The [nucleolus](nucleolus.md) hears only one kind of complaint: "on our own, we could get more". But a coalition is also strong because of what it can **prevent**. The modiclus, or *modified nucleolus*, introduced by Peter Sudhölter, takes both into account.

---

## What the nucleolus does not see

Go back to the glove game: players 1 and 2 own one left glove each, player 3 owns the only right one, and a pair is worth 1. The nucleolus is $(0, 0, 1)$.

It ignores that players 1 and 2, together, have enormous power. On their own they produce $v(\{1,2\}) = 0$, but without them player 3 produces nothing either. In the [dual game](transforms.md#the-dual-game), which measures what can be prevented, $v^*(\{1,2\}) = 1$.

---

## Definition

Let $e(S,x) = v(S) - x(S)$ be the excess of $S$. For each ordered pair of coalitions $(S,T)$, the difference

$$
e(S,x) - e(T,x)
$$

measures how much more dissatisfied $S$ is than $T$: it is the **envy** of $S$ towards $T$.

!!! note "Definition"
    The **modiclus** is the efficient allocation $x$ for which the list of differences $e(S,x) - e(T,x)$, over all pairs of coalitions and in decreasing order, is lexicographically smallest.

The nucleolus reduces the largest complaint. The modiclus first reduces the largest **inequality** between complaints.

!!! abstract "Theorem"
    The modiclus exists and is unique in every game.

??? note "Proof"
    **Existence.** Taking $T = \emptyset$, the largest difference is at least $e(S,x)$ for every $S$. Bounding it by a constant forces $x_i \ge v(\{i\}) - c$ for every $i$ and, with efficiency, confines $x$ to a compact set. There, the argument used for the [nucleolus](nucleolus.md#definition) applies.

    **Uniqueness.** The differences are affine functions of $x$. The midpoint argument shows that at two minimizers $x$ and $y$ all differences coincide. Taking $T = \emptyset$ gives $e(S,x) = e(S,y)$ for every $S$, and hence $x = y$. $\blacksquare$

---

## Reading it through the dual game

If $x$ is efficient, the excess in the dual game is the opposite of the excess of the complement:

$$
v^*(S) - x(S) = -\,e(N \setminus S,\, x).
$$

So $e(S,x) - e(T,x)$ is the sum of an excess in $v$, that of $S$, and an excess in $v^*$, that of $N \setminus T$. The modiclus treats what coalitions can **achieve** and what they can **prevent** equally.

!!! abstract "Proposition"
    The modiclus is **self-dual**: that of $v$ equals that of $v^*$.

??? note "Proof"
    Going from $v$ to $v^*$ replaces $e(S,x)$ by $-e(N \setminus S, x)$. The difference for $(S,T)$ becomes $e(N \setminus T, x) - e(N \setminus S, x)$, which was already in the list, for the pair $(N \setminus T, N \setminus S)$. The sorted list is the same. $\blacksquare$

There is also a construction that reduces it to the prenucleolus. Duplicate the players: each $i$ gets a copy $i^*$. On $N \cup N^*$, define the **dual cover**

$$
\tilde v(S \cup T^*) = \max\{\, v(S) + v^*(T),\; v^*(S) + v(T) \,\}.
$$

!!! abstract "Theorem (Sudhölter, 1997)"
    The modiclus of $v$ is the restriction to $N$ of the prenucleolus of $\tilde v$.

---

## By hand

In the glove game, players 1 and 2 are symmetric. By uniqueness they receive the same, and $x = (a, a, 1-2a)$.

The largest difference is the largest excess minus the smallest one. For $0 \le a \le \frac12$:

- The largest excess is $e(\{1,3\},x) = a$.
- The smallest is the more negative of $e(\{1,2\},x) = -2a$ and $e(\{3\},x) = -(1-2a)$.

The largest difference is therefore

$$
a + \max\{2a,\; 1-2a\} =
\begin{cases} 1 - a & a \le \frac14, \\ 3a & a \ge \frac14. \end{cases}
$$

The minimum is at $a = \frac14$. The modiclus is $(\frac14, \frac14, \frac12)$: each **side of the market** receives half.

The drawing reaches the same result without using symmetry. It lowers the largest difference allowed between the excesses of two coalitions, until a single split is left:

<div
  data-drawing="modiclus"
  data-python-game="gloves"
  data-game='{"players": ["1", "2", "3"], "v": {"13": 1, "23": 1, "123": 1}}'
></div>

| Solution | Player 1 | Player 2 | Player 3 |
|---|---|---|---|
| Nucleolus | 0 | 0 | 1 |
| Shapley value | 1/6 | 1/6 | 2/3 |
| Modiclus | 1/4 | 1/4 | 1/2 |

The nucleolus assumes that the owners of left gloves compete. The modiclus considers that they may join forces. The price of this view is stability: here the core is $\{(0,0,1)\}$, and the modiclus lies outside it.

```python
from tucoopy import Game
from tucoopy.solutions import modiclus, nucleolus

gloves = Game.from_value_function(
    n_players=3, value_fn=lambda S: float(2 in S and len(S) >= 2)
)
rounded = lambda x: [round(xi, 4) + 0.0 for xi in x]

result = modiclus(gloves)
print(rounded(nucleolus(gloves).x), rounded(result.x))  # [0.0, 0.0, 1.0] [0.25, 0.25, 0.5]
print(round(result.levels[0], 4))  # 0.75
```

The library needs the value of **all** $2^n$ coalitions. `Game.from_value_function` already fills in all of them; with `from_coalitions`, provide the zeros too.

---

## Weights that represent the vote

A weighted vote can be described by many different weights. Is there a canonical choice?

If the game is proper and strong, Peleg (1968) showed that the nucleolus works as a weight vector. Outside that case, it may fail.

!!! abstract "Theorem (Sudhölter, 1996)"
    In every weighted voting game, the modiclus is a weight vector that represents the game: with a suitable quota, the winning coalitions are exactly the same.

In $[5;\, 3, 2, 2, 1]$, the nucleolus gives zero to player 4 and the same to the other three. With these weights, $\{2,3\}$, which loses, weighs as much as $\{1,2\}$, which wins. The modiclus recovers the original weights:

```python
def separates(game, x):
    """Does every winning coalition weigh more than every losing one?"""
    n = game.n_players
    weight = lambda S: sum(x[i] for i in range(n) if S >> i & 1)
    win = [weight(S) for S in range(1 << n) if game.value(S) == 1]
    lose = [weight(S) for S in range(1 << n) if game.value(S) == 0]
    return min(win) > max(lose) + 1e-9


w = [3, 2, 2, 1]
vote = Game.from_value_function(
    n_players=4, value_fn=lambda S: float(sum(w[i] for i in S) >= 5)
)
for x in (nucleolus(vote).x, modiclus(vote).x):
    print(rounded(x), separates(vote, x))
# [0.3333, 0.3333, 0.3333, 0.0] False
# [0.375, 0.25, 0.25, 0.125] True
```

---

## Properties

- It is efficient and covariant, treats symmetric players equally, and gives 0 to null players.
- It is individually rational in superadditive games.
- In [convex games](convex_games.md), it belongs to the core (Sudhölter, 1997).
- In **constant-sum** games, where $v(S) + v(N \setminus S) = v(N)$, we have $v = v^*$, and it coincides with the prenucleolus.
- It is **not** additive and, in general, it neither belongs to the core nor satisfies the Davis–Maschler [reduced game property](reduced_games.md).

!!! tip "When to use it"
    Prefer the **nucleolus** when the concern is to keep groups from leaving the agreement. Prefer the **modiclus** when the power to block should count too, as in voting and in markets with two organized sides.

The computation compares all pairs of coalitions and quickly becomes expensive. See the timings in [Optimizing performance](../guides/performance.md).
