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

    Company 1 objects against company 3: it forms $\{1,2\}$, worth 80, and proposes $y = (38, 42)$. To answer, company 3 needs $\{2,3\}$, giving at least 42 to company 2 and keeping 33.3 for itself. That is 75.3, but $v(\{2,3\}) = 70$. Alone, it is worth 0.

    The objection is justified, and equal division does not belong to the bargaining set.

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

The bargaining set check is a bounded search meant for few players. Finding a justified objection proves that the point is outside. Finding none is strong evidence, not a proof.

!!! info "Coalition structures"
    In the literature, these concepts are usually defined for any partition of the players into coalitions. Here we assume that the grand coalition has formed, as the library does.
