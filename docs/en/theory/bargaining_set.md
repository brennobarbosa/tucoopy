# Bargaining set and kernel

The core discards an agreement as soon as some coalition can do better. But a threat is only serious if it survives an answer. The **bargaining set** formalizes this exchange of objections and counterobjections.

On this page, $x$ is always an imputation, and $e(S,x) = v(S) - x(S)$ is the [excess](notation.md) of $S$.

---

## Objections and counterobjections

!!! note "Definition"
    Let $k \ne l$ be players.

    - An **objection** of $k$ against $l$ at $x$ is a pair $(P, y)$ with $k \in P$, $l \notin P$, $y(P) = v(P)$, and $y_i > x_i$ for all $i \in P$.
    - A **counterobjection** of $l$ is a pair $(Q, z)$ with $l \in Q$, $k \notin Q$, $z(Q) = v(Q)$, $z_i \ge x_i$ for all $i \in Q$, and $z_i \ge y_i$ for all $i \in P \cap Q$.

    An objection without a counterobjection is **justified**. The **bargaining set** $\mathcal{M}$ contains the imputations at which nobody has a justified objection.

In words:

- **$k$:** "I can form $P$ without you, and everyone there gains."
- **$l$:** "And I can form $Q$ without you, keeping what my partners have and matching what you offered them."

If the core is non-empty, it is contained in $\mathcal{M}$: with no positive excess there is not even an objection.

!!! example "Equal division in the pipeline"
    The core of the [pipeline](tu_games.md) is empty. Take $x = (33.3,\; 33.3,\; 33.3)$.

    Company 1 objects against company 3: it forms $\{1,2\}$, worth 80, and proposes $y = (40, 40)$. To answer, company 3 needs $\{2,3\}$, giving at least 40 to company 2 and keeping 33.3 for itself. That is 73.3, but $v(\{2,3\}) = 70$. Alone, it is worth 0.

    The objection is justified, and equal division does not belong to the bargaining set.

The drawing shows the objections as a conversation. Drag the point to try other splits, and choose in the list the dispute that you want to follow. The bargaining set of this game is a single split, marked in blue, and the red area has the splits in which the chosen objection has no answer:

<div
  data-drawing="bargaining"
  data-python-game="pipeline"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 80, "13": 60, "23": 70, "123": 100}}'
></div>

---

## The kernel

The kernel summarizes this dispute in one number per pair of players.

!!! note "Definition"
    The **surplus** of $k$ against $l$ at $x$ is

    $$
    s_{kl}(x) = \max\{e(S,x) : k \in S,\; l \notin S\}.
    $$

    The **kernel** $\mathcal{K}$ is the set of imputations at which, for every pair $k \ne l$,

    $$
    s_{kl}(x) > s_{lk}(x) \;\Rightarrow\; x_l = v(\{l\}).
    $$

    The **prekernel** requires $s_{kl}(x) = s_{lk}(x)$ for every pair and drops individual rationality.

$s_{kl}$ is the most $k$ can gain, or the least it can lose, by acting without $l$. In the kernel these forces balance. The only exception is a player who already receives just what they can secure alone: there is nothing to take from them.

!!! example "Balance in the pipeline"
    At $x = (33.3,\; 43.3,\; 23.3)$, the three pairs have the same excess, $10/3$. Between any two players, each threatens the other through the third with the same force. This point is in the kernel.

The drawing reaches the kernel from any split. In each step, one player gives part of what they receive to another, until the threats between the two are equal. Stearns (1968) studied these transfers and showed that they always lead to the kernel. Drag the ring to change the start:

<div
  data-drawing="kernel"
  data-python-game="pipeline"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 80, "13": 60, "23": 70, "123": 100}}'
></div>

With three players, the kernel is always a single allocation, the nucleolus. With more players it can have several, and then the start makes a difference.

---

## How the concepts fit together

!!! abstract "Theorem (Davis–Maschler)"
    $\mathcal{K} \subseteq \mathcal{M}$.

??? note "Proof"
    Let $x \in \mathcal{K}$ and let $(P,y)$ be an objection of $k$ against $l$. If $x_l = v(\{l\})$, player $l$ answers alone, with $Q = \{l\}$.

    Otherwise, $s_{lk}(x) \ge s_{kl}(x)$. Let $Q$ be a coalition attaining $s_{lk}(x)$. Then $e(Q,x) \ge s_{kl}(x) \ge e(P,x)$. Player $l$ must pay $y$ on $P \cap Q$ and at least $x$ on $Q \setminus P$. Since $y(P) = v(P)$ and $y > x$ on $P \setminus Q$, which contains $k$,

    $$
    y(P \cap Q) = v(P) - y(P \setminus Q) < v(P) - x(P \setminus Q).
    $$

    Adding $x(Q \setminus P)$ to both sides and using $v(P) = e(P,x) + x(P)$,

    $$
    y(P \cap Q) + x(Q \setminus P) < e(P,x) + x(Q) \le e(Q,x) + x(Q) = v(Q).
    $$

    The value of $Q$ covers these payments. Giving the remainder to $l$ yields a counterobjection. $\blacksquare$

!!! abstract "Theorem (Schmeidler, 1969)"
    The [nucleolus](nucleolus.md) belongs to the kernel. Hence, if there are imputations, the kernel and the bargaining set are non-empty.

??? note "Proof"
    Let $x$ be the nucleolus and suppose $s_{kl}(x) > s_{lk}(x)$ with $x_l > v(\{l\})$. Transfer a small amount $\delta > 0$ from $l$ to $k$.

    The excesses of coalitions containing both or neither do not change. Those of coalitions containing $k$ but not $l$ decrease. Those of coalitions containing $l$ but not $k$ increase, but for small $\delta$ they stay below $s_{kl}(x) - \delta$. So among the coalitions with excess at least $s_{kl}(x)$, none gets worse, at least one improves, and no other reaches that level. The sorted list of excesses becomes lexicographically smaller, contradicting the choice of $x$. $\blacksquare$

In short:

$$
\text{nucleolus} \in \mathcal{K} \subseteq \mathcal{M},
\qquad
C(v) \subseteq \mathcal{M}.
$$

The bargaining set exists even when the core is empty, which was the motivation of Aumann and Maschler (1964). In [convex games](convex_games.md), $\mathcal{M}$ coincides with the core.

---

## The Mas-Colell bargaining set

There are two classical bargaining sets. The one above is due to Davis and Maschler, and its disputes are always between **two players**: $k$ threatens $l$, and $l$ must answer without the help of $k$. Mas-Colell (1989) proposed another one, in which the dispute is between **coalitions** and nobody is accused in particular.

!!! note "Definition"
    Let $x$ be an efficient allocation.

    - An **objection** is a pair $(P, y)$ with $y(P) = v(P)$ and $y_i \ge x_i$ for all $i \in P$, with at least one strict inequality.
    - A **counterobjection** is a pair $(Q, z)$ with $z(Q) = v(Q)$, $z_i \ge y_i$ for all $i \in P \cap Q$ and $z_i \ge x_i$ for all $i \in Q \setminus P$, with at least one strict inequality.

    The **Mas-Colell bargaining set** $\mathcal{MB}$ is the set of allocations at which every objection has a counterobjection.

The difference is who can answer. Here any coalition $Q$ will do, even one that includes the player who objected. Answering is easier, so fewer objections are justified, and the set tends to be larger.

!!! example "Three partners and a majority"
    Ana, Bia and Caio share 60, and any two of them can get the 60 without the third. Take the split $x = (10, 25, 25)$.

    Ana objects against Bia: they form $\{\text{Ana}, \text{Caio}\}$ and proposes 24 for Ana and 36 for Caio.

    - **Davis–Maschler.** Bia must answer without Ana. With Caio, that means paying 36 and keeping 25, which adds up to 61. The objection is justified, and $x \notin \mathcal{M}$.
    - **Mas-Colell.** Bia can turn to Ana, who made the objection. Together they have 60, and 24 for Ana and 25 for Bia are enough. The objection has an answer. So do all the others, and $x \in \mathcal{MB}$.

    In this game, $\mathcal{M}$ contains only the equal split, $(20, 20, 20)$. Among the imputations, $\mathcal{MB}$ contains all those in which nobody receives 30 or more.

??? note "Proof"
    **Davis–Maschler.** Suppose $x_1 < x_2$. Player 1 offers player 3 the amount $y_3 = 60 - x_2 + \varepsilon$ and keeps $y_1 = x_2 - \varepsilon$, which is more than $x_1$ for small $\varepsilon$. Also, $y_3 > 60 - x_2 \ge x_3$. To answer with player 3, player 2 would need $x_2 + y_3 = 60 + \varepsilon$. Alone, player 2 is worth $0 < x_2$. The objection is justified. By symmetry, everyone receives the same in $\mathcal{M}$, and the equal split belongs to it because it is the nucleolus.

    **Mas-Colell.** Only a pair $\{i,j\}$ can make an objection $(\{i,j\}, y)$. The third player, $k$, answers with $i$ when $y_i + x_k < 60$, and with $j$ when $y_j + x_k < 60$. The objection is justified exactly when $y_i \ge 60 - x_k$ and $y_j \ge 60 - x_k$. Since $y_i + y_j = 60$, there is such an objection if and only if $2(60 - x_k) \le 60$, that is, $x_k \ge 30$. $\blacksquare$

What is known about the relation between the two:

- Both contain the core, where there are no objections.
- $\mathcal{MB}$ contains the prekernel in every TU game, so it is never empty (Mas-Colell, 1989).
- In superadditive games, $\mathcal{M} \subseteq \mathcal{MB}$. Without superadditivity, the inclusion can fail (Holzman, 2001).

The title of Mas-Colell's paper, "an equivalence theorem", comes from another result: in an exchange economy with a continuum of participants, his bargaining set coincides with the market equilibrium allocations. It is the counterpart, for objections with answers, of Aumann's theorem about the core.

In the library, the class `BargainingSet` checks the set of Davis and Maschler, and `MasColellBargainingSet` checks this one.

---

## In code

```python
from tucoopy import Game
from tucoopy.geometry import BargainingSet, KernelSet
from tucoopy.solutions import nucleolus

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
equal = [100 / 3] * 3
nuc = nucleolus(pipeline).x

print(BargainingSet(pipeline).contains(equal), KernelSet(pipeline).contains(equal))  # False False
print(BargainingSet(pipeline).contains(nuc), KernelSet(pipeline).contains(nuc))  # True True

w = BargainingSet(pipeline).check(equal).witness
print(w.i, w.j)  # 0 2: player 0 has a justified objection against player 2
```

The game of the majority, from the example above:

```python
from tucoopy.geometry import MasColellBargainingSet

majority = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): 60.0},
)
x = [10, 25, 25]
print(BargainingSet(majority).contains(x), MasColellBargainingSet(majority).contains(x))  # False True

w = MasColellBargainingSet(majority).check([0, 20, 40]).witness
print(w.coalition, w.y)  # 3 [30.0, 30.0, 0.0]
```

Coalition 3 is $\{0, 1\}$ in binary. If its players take 30 each, player 2 has nothing better to offer to either of them.

Both checks go through all the coalitions, so they are exact up to rounding, but only fit few players: 4 by default for `BargainingSet`, and 8 for `MasColellBargainingSet`. The parameter `n_max` changes the limit.

!!! info "Coalition structures"
    In the literature, these concepts are usually defined for any partition of the players into coalitions. Here we assume that the grand coalition has formed, as the library does.
