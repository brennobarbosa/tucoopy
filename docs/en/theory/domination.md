# Domination and stable sets

The [core](stability.md) asks whether a coalition can get more than it receives. Von Neumann and Morgenstern started from another question: between two specific divisions, which one overturns which?

---

## Domination

!!! note "Definition"
    Let $x$ and $y$ be imputations. $y$ **dominates** $x$ through $S \ne \emptyset$ if

    $$
    y_i > x_i \ \text{ for all } i \in S
    \qquad\text{and}\qquad
    y(S) \le v(S).
    $$

    We say that $y$ dominates $x$ if this happens for some coalition $S$.

Everyone in $S$ prefers $y$, and $S$ is strong enough to carry out its part of $y$. Both requirements are needed: wanting without being able threatens nobody.

!!! abstract "Theorem"
    Every imputation in the core is undominated. If, in addition, $v(N) \ge v(S) + \sum_{i \notin S} v(\{i\})$ for every $S$, as in superadditive games, then the core is **exactly** the set of undominated imputations.

??? note "Proof"
    If $y$ dominates $x$ through $S$, then $x(S) < y(S) \le v(S)$, and $x$ is not in the core.

    For the converse, let $x$ be an imputation outside the core and $S \ne N$ with $v(S) > x(S)$. Split the gain equally inside $S$ and the remainder equally outside:

    $$
    y_i = \begin{cases}
    x_i + \dfrac{v(S) - x(S)}{\lvert S\rvert} & i \in S, \\[2ex]
    v(\{i\}) + \dfrac{v(N) - v(S) - \sum_{j \notin S} v(\{j\})}{n - \lvert S\rvert} & i \notin S.
    \end{cases}
    $$

    Then $y(N)=v(N)$, and by the assumption $y_i \ge v(\{i\})$ for everyone. So $y$ is an imputation with $y(S) = v(S)$ that dominates $x$. $\blacksquare$

---

## Stable sets

Domination is not transitive and can form cycles. Von Neumann and Morgenstern proposed looking not for one division but for a **set** of divisions that holds together as a whole.

!!! note "Definition"
    A set $V$ of imputations is **stable** if it satisfies:

    - **Internal stability:** no element of $V$ dominates another element of $V$.
    - **External stability:** every imputation outside $V$ is dominated by some element of $V$.

Think of $V$ as a social norm: agreements within the norm do not attack each other, and any agreement outside it is overturned by one that respects it.

### Example: three players, majority rule

Every pair and the grand coalition are worth 1, and each player alone is worth 0. The core is empty, but

$$
V = \left\{ \left(\tfrac12, \tfrac12, 0\right),\ \left(\tfrac12, 0, \tfrac12\right),\ \left(0, \tfrac12, \tfrac12\right) \right\}
$$

is stable.

??? note "Verification"
    *Internal.* To dominate, two players must improve at once. Between two elements of $V$, only one player improves.

    *External.* Let $x$ be an imputation outside $V$. If two players receive less than $1/2$, the element of $V$ that gives $1/2$ to both dominates $x$. Otherwise two players receive at least $1/2$; since the sum is 1, they receive exactly $1/2$ each, and $x \in V$. $\blacksquare$

The same game has infinitely many other stable sets, for example $\{x : x_3 = c\}$ with $0 \le c < 1/2$. There, player 3 gets a fixed amount and the other two fight over the rest.

---

## Relation to the core

- Every stable set **contains the core**, since an undominated point cannot be left out.
- If the core is itself stable, it is the **only** stable set. This happens in [convex games](convex_games.md) (Shapley, 1971).
- There may be many stable sets, and there may be none: Lucas (1968) built a ten-player game without a stable set.

This multiplicity makes the notion rich to interpret and hard to compute. The library does not implement it.
