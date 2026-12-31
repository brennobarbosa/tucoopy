# Reduced games and consistency

Three partners settle on an agreement $x$. One of them takes their share and leaves. The two who stay look at what is left and ask:

> If we applied the same rule now, just between us, would we reach the same result?

A solution that always answers "yes" is **consistent**. To formalize this, we must say which game the remaining players are playing.

---

## The Davis–Maschler reduced game

!!! note "Definition"
    Let $x$ be an allocation and $\emptyset \ne S \subseteq N$. The **reduced game** $(S, v_{S,x})$ is given by $v_{S,x}(\emptyset) = 0$ and

    $$
    v_{S,x}(T) = \begin{cases}
    v(N) - x(N \setminus S) & T = S, \\[1ex]
    \displaystyle\max_{Q \subseteq N \setminus S} \bigl(v(T \cup Q) - x(Q)\bigr) & \emptyset \ne T \subsetneq S.
    \end{cases}
    $$

The whole group $S$ shares what is left. A smaller coalition $T$ may call back any players $Q$ who left, as long as it pays them what the agreement already gave, and keeps the rest.

!!! note "Definition"
    A solution $\sigma$ has the **reduced game property** (RGP) if, for every game, every $x \in \sigma(N,v)$, and every $S \ne \emptyset$, the restriction $x_S$ belongs to $\sigma(S, v_{S,x})$.

---

## The core is consistent

!!! abstract "Theorem (Peleg, 1986)"
    The core satisfies RGP. The converse also holds: if $n \ge 2$, $x$ is efficient, and $x_S$ is in the core of $(S, v_{S,x})$ for every pair $S$, then $x$ is in the core of $(N,v)$.

??? note "Proof"
    **RGP.** Let $x$ be in the core. $x_S$ is efficient in the reduced game, since $x(S) = v(N) - x(N \setminus S)$. For $\emptyset \ne T \subsetneq S$,

    $$
    v_{S,x}(T) - x(T) = \max_{Q \subseteq N \setminus S} \bigl(v(T \cup Q) - x(T \cup Q)\bigr) \le 0.
    $$

    **Converse.** Let $T$ be a non-empty proper coalition. Choose $i \in T$ and $j \notin T$, and consider $S = \{i,j\}$. Taking $Q = T \setminus \{i\}$ in the definition,

    $$
    x_i \ge v_{S,x}(\{i\}) \ge v(T) - x(T \setminus \{i\}),
    $$

    that is, $x(T) \ge v(T)$. $\blacksquare$

The converse says something practical: to know whether an agreement is stable, it is enough that **every pair of players** is satisfied in its reduced game.

The drawing below shows what the theorem says with four partners. Each point of the tetrahedron is a split, and the green solid is the core. Davi receives a share and leaves, which cuts the tetrahedron. In the triangle that results, Ana, Bia and Caio share what is left:

<div
  data-drawing="four"
  data-options='{ "controls": false }'
  data-game='{ "v": { "Ana,Bia": 60, "Ana,Caio": 40, "Bia,Caio": 20, "Ana,Davi": 30, "Bia,Davi": 20, "Caio,Davi": 10, "Ana,Bia,Caio": 100, "Ana,Bia,Davi": 90, "Ana,Caio,Davi": 70, "Bia,Caio,Davi": 50, "Ana,Bia,Caio,Davi": 140 } }'
></div>

The green part of the triangle is the core of the reduced game among the three. Move the slider to change what Davi receives: while it is in the green strip, there is a stable agreement for those who stay. You can also choose another partner to leave.

---

## Prekernel and prenucleolus

A two-player game has a natural solution, the **standard solution**: each player gets what they can secure alone, and the surplus is split in half.

$$
x_i = v(\{i\}) + \tfrac12\bigl(v(\{i,j\}) - v(\{i\}) - v(\{j\})\bigr).
$$

For a pair $S = \{i,j\}$ we have $v_{S,x}(\{i\}) - x_i = s_{ij}(x)$, the surplus used to define the [kernel](bargaining_set.md). So an efficient allocation is in the **prekernel** exactly when every pair divides its reduced game by the standard solution.

The **prenucleolus** also satisfies RGP. Sobolev (1975) showed that, together with covariance and anonymity, this property determines it among single-valued solutions.

Let us check this on the [pipeline](tu_games.md):

```python
from itertools import combinations

from tucoopy import Game
from tucoopy.solutions import prenucleolus, shapley_value


def reduced_game(game, x, keep):
    """Davis-Maschler reduced game on the players `keep`, renumbered from 0."""
    n = game.n_players
    out = [j for j in range(n) if j not in keep]
    subsets = [Q for r in range(len(out) + 1) for Q in combinations(out, r)]
    worth = lambda players: game.value(sum(1 << p for p in players))

    values = {tuple(range(len(keep))): worth(range(n)) - sum(x[j] for j in out)}
    for r in range(1, len(keep)):
        for T in combinations(range(len(keep)), r):
            members = [keep[t] for t in T]
            values[T] = max(worth([*members, *Q]) - sum(x[j] for j in Q) for Q in subsets)
    return Game.from_coalitions(n_players=len(keep), values=values)


pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
rounded = lambda x: [round(xi, 2) for xi in x]

x = prenucleolus(pipeline).x
print(rounded(x))  # [33.33, 43.33, 23.33]
print(rounded(prenucleolus(reduced_game(pipeline, x, [0, 1])).x))  # [33.33, 43.33]

y = shapley_value(pipeline)
print(rounded(y))  # [33.33, 38.33, 28.33]
print(rounded(shapley_value(reduced_game(pipeline, y, [0, 1]))))  # [30.83, 40.83]
```

The prenucleolus repeats itself. The Shapley value does not.

---

## The Shapley value is consistent too, with another reduction

Hart and Mas-Colell (1989) define the reduced game differently. The coalition $T$ takes along **everyone** who left and pays them what the solution $\sigma$ itself would give in the subgame they form:

$$
v^{\sigma}_{S}(T) = v(T \cup S^c) - \sum_{j \in S^c} \sigma_j\bigl(T \cup S^c, v\bigr),
\qquad S^c = N \setminus S.
$$

With this reduction, the Shapley value is consistent. Moreover, it is the only consistent single-valued solution that coincides with the standard solution on two-player games.

!!! tip "What to compare"
    The prenucleolus and Shapley agree on two-player games, and both are consistent. They differ in **how those who stay evaluate their alternatives**: by choosing the best partners at prices already agreed, or by taking everyone along and redoing the division.
