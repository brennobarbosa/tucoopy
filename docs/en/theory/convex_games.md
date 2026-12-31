# Convex games

In a **convex** game, each player's contribution grows with the size of the group they join. It is a snowball effect, and with it almost all the difficulties of the theory disappear. The definition and its equivalent form in terms of marginal contributions are in [Game properties](game_classes.md#convexity).

---

## Marginal vectors

!!! note "Definition"
    Let $\pi = (i_1, \dots, i_n)$ be an order of the players. The **marginal vector** $x^\pi$ pays each player what they add on arrival:

    $$
    x^\pi_{i_k} = v(\{i_1, \dots, i_k\}) - v(\{i_1, \dots, i_{k-1}\}).
    $$

    The **Weber set** is the convex hull of the $n!$ marginal vectors.

Every marginal vector is efficient, and their average is the [Shapley value](shapley_value.md).

!!! abstract "Theorem (Shapley, 1971; Ichiishi, 1981)"
    The following are equivalent:

    1. $(N,v)$ is convex.
    2. Every marginal vector belongs to the core.
    3. The core equals the Weber set.

??? note "Proof"
    **(1 ⇒ 2)** Fix $\pi$ and a coalition $S = \{j_1, \dots, j_m\}$, listed in the order in which its members appear in $\pi$. When $j_k$ arrives, at least $j_1, \dots, j_{k-1}$ are already present. By convexity,

    $$
    x^\pi_{j_k} \ge v(\{j_1, \dots, j_k\}) - v(\{j_1, \dots, j_{k-1}\}).
    $$

    Summing over $k$, the terms cancel and $x^\pi(S) \ge v(S)$.

    **(2 ⇒ 1)** Given $S$ and $T$, take an order that starts with $S \cap T$, continues with $S \setminus T$, then $T \setminus S$, and finally the rest. For $x = x^\pi$ we have $x(S \cap T) = v(S \cap T)$, $x(S) = v(S)$, and $x(S \cup T) = v(S \cup T)$. Since $x$ is in the core,

    $$
    v(T) \le x(T) = x(S \cup T) + x(S \cap T) - x(S) = v(S \cup T) + v(S \cap T) - v(S).
    $$

    **(2 ⇔ 3)** The core is convex. If it contains the marginal vectors, it contains the Weber set. The opposite inclusion, core inside Weber, holds for **every** game (Weber, 1988). That (3) implies (2) is immediate. $\blacksquare$

---

## What convexity buys

- The core is non-empty, and its vertices are exactly the marginal vectors.
- The Shapley value lies in the core. Fairness and stability stop competing.
- The core is the only [stable set](domination.md) (Shapley, 1971).
- The [bargaining set](bargaining_set.md) coincides with the core, and the kernel reduces to the nucleolus (Maschler, Peleg, and Shapley, 1971).
- Every subgame is convex too.

---

## Seeing the core as the Weber set

Consider $v(\{1,2\})=60$, $v(\{1,3\})=40$, $v(\{2,3\})=20$, and $v(N)=100$, with single players worth 0.

<div
  class="tucoopjs-figure"
  data-tucoopjs-demo="simplex"
  data-tucoopjs-height="600"
  data-tucoopjs-player='{
  "enableBlockingRegionOverlay": true
  }'
  data-tucoopjs-draw='{
  "showCore": true
  }'
  data-tucoopjs-spec='{
    "schema_version": "0.2.0",
    "game": {
      "n_players": 3,
      "player_labels": ["P1", "P2", "P3"],
      "characteristic_function": [
        { "coalition_mask": 1, "value": 0 },
        { "coalition_mask": 2, "value": 0 },
        { "coalition_mask": 4, "value": 0 },
        { "coalition_mask": 3, "value": 60 },
        { "coalition_mask": 5, "value": 40 },
        { "coalition_mask": 6, "value": 20 },
        { "coalition_mask": 7, "value": 100 }
      ]
    },
    "series": []
  }'
></div>
<div class="tucoopjs-caption">
  Demo (tucoopjs): in a convex game, the vertices of the core are the marginal vectors.
</div>

```python
from tucoopy import Game
from tucoopy.geometry import Core, weber_marginal_vectors
from tucoopy.properties import is_convex
from tucoopy.solutions import shapley_value

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)
as_set = lambda points: {tuple(round(xi, 6) + 0.0 for xi in x) for x in points}

print(is_convex(g))  # True
print(as_set(Core(g).vertices()) == as_set(weber_marginal_vectors(g)))  # True
print(Core(g).contains(shapley_value(g)))  # True
```

---

## Where they appear

**Bankruptcy.** An estate $E$ does not cover the debts $d_1, \dots, d_n$. The value of $S$ is what is left after paying the other creditors in full:

$$
v(S) = \max\{0,\; E - d(N \setminus S)\}.
$$

This game is convex. It returns on the [nucleolus](nucleolus.md#the-talmud-problem) page, linked to a problem from the Talmud.

**Airports.** Larger planes need longer runways, and the cost of $S$ is that of the longest runway needed: $c(S) = \max_{i \in S} c_i$. The cost function is concave, so $v = -c$ is convex. The Shapley value has a simple reading: each stretch of runway is split equally among the planes that use it (Littlechild and Owen, 1973).

```python
from tucoopy.games import airport_game, bankruptcy_game

print(is_convex(bankruptcy_game(200, [100, 200, 300])))  # True

airport = airport_game([1, 2, 4])  # values are costs with a negative sign
print(is_convex(airport), [round(-xi, 3) for xi in shapley_value(airport)])
# True [0.333, 0.833, 2.833]
```

The first stretch, of cost 1, is split three ways. The second, also of cost 1, two ways. The last one, of cost 2, falls on the largest plane.
