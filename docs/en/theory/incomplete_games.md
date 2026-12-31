# Incomplete games

Ana, Bia and Caio want to start a company. On their own, none of them earns anything. Ana and Bia have worked together before and earned 60. A study says that the three of them would earn 100. How much would Ana and Caio be worth as a pair? And Bia and Caio? Nobody knows, because these pairs never existed.

This is the usual situation. A game with $n$ players has $2^n - 1$ values, and in practice we know few of them. Even so, it is possible to reach conclusions.

---

## Extensions

!!! note "Definition"
    An **incomplete game** $(N, \mathcal{K}, v)$ gives the value $v(S)$ only for the coalitions $S$ in a collection $\mathcal{K}$, with $\emptyset \in \mathcal{K}$ and $v(\emptyset) = 0$. Given a class of games, an **extension** is a complete game in that class with the same values on $\mathcal{K}$.

The idea comes from Willson (1993). The class stands for what we assume about the missing values:

| Assumption | What it says |
|---|---|
| Monotonicity | a coalition is worth at least as much as any part of it |
| Superadditivity | two separate coalitions are worth at least as much together as apart |
| Convexity | the larger the group, the more a new player adds to it |

With no assumption at all, the missing values could be any numbers, and there would be nothing to conclude.

When the values of every coalition are bounded, the smallest and the largest value among all extensions form the **lower game** $\underline{v}$ and the **upper game** $\overline{v}$.

---

## The superadditive case

If joining forces never hurts, a coalition is worth at least what it gets by splitting into known groups. And, inside a known group $T$, it cannot be worth so much that the others are left with less than they can guarantee.

!!! abstract "Theorem"
    Suppose that $\mathcal{K}$ contains $N$ and every single player, and let $\underline{v}(S)$ be the largest sum $v(S_1) + \dots + v(S_k)$ among the partitions of $S$ into coalitions of $\mathcal{K}$. There is a superadditive extension if and only if $\underline{v}(T) \le v(T)$ for every $T \in \mathcal{K}$. In that case, $\underline{v}$ is the lower game, and the upper game is

    $$
    \overline{v}(S) = \min_{T \in \mathcal{K},\; T \supseteq S} \bigl( v(T) - \underline{v}(T \setminus S) \bigr).
    $$

??? note "Proof"
    **Lower game.** In an extension $w$, superadditivity gives $w(S) \ge v(S_1) + \dots + v(S_k)$ for every partition of $S$ into known coalitions, so $w(S) \ge \underline{v}(S)$. In particular, $v(T) \ge \underline{v}(T)$ for $T \in \mathcal{K}$. Conversely, suppose that this condition holds. The partition of $T$ into a single group shows that $\underline{v}(T) \ge v(T)$, so $\underline{v}$ agrees with $v$ on $\mathcal{K}$. Moreover, a partition of $S$ together with one of $S'$ is a partition of $S \cup S'$, so $\underline{v}$ is superadditive. Hence $\underline{v}$ is an extension, and the smallest one.

    **Upper game.** Let $w$ be an extension and $T \supseteq S$ a known coalition. Then $v(T) \ge w(S) + w(T \setminus S) \ge w(S) + \underline{v}(T \setminus S)$, which gives $w(S) \le \overline{v}(S)$. It remains to show that the limit is reached. If $S \notin \mathcal{K}$, add $S$ to the known coalitions, with value $\overline{v}(S)$. The condition of the first part still holds:

    - a partition of $T \in \mathcal{K}$ that uses $S$ adds up to at most $\overline{v}(S) + \underline{v}(T \setminus S) \le v(T)$;
    - a partition of $S$ adds up to at most $\underline{v}(S)$, and $\underline{v}(S) + \underline{v}(T \setminus S) \le \underline{v}(T) = v(T)$ for every known $T \supseteq S$, so $\underline{v}(S) \le \overline{v}(S)$.

    Therefore, some extension gives $S$ the value $\overline{v}(S)$. $\blacksquare$

In the company of the example, each unknown pair may be worth from 0 to 100:

```python
from tucoopy.uncertainty import IncompleteGame, value_bounds

known = {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100}
game = IncompleteGame(3, known, assume="superadditive")
bounds = value_bounds(game)
print(bounds.lower)  # [0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 100.0]
print(bounds.upper)  # [0.0, 0.0, 0.0, 60.0, 0.0, 100.0, 100.0, 100.0]
```

Each limit is reached by some extension, but usually not all at the same time: the upper game may not be superadditive.

---

## Which agreements are stable?

An allocation is in the core when no coalition is worth more than it receives. If values are missing, there are three possible answers: it is in the core **always**, **sometimes** or **never**.

!!! abstract "Theorem"
    Let $x$ be an allocation with $x(N) = v(N)$.

    1. $x$ is in the core of every extension if and only if $x(S) \ge \overline{v}(S)$ for every $S$.
    2. In the superadditive case of the previous theorem, $x$ is in the core of some extension if and only if $x(S) \ge v(S)$ for every $S \in \mathcal{K}$.

??? note "Proof"
    **1.** If $x(S) \ge \overline{v}(S)$ for every $S$, then $x(S) \ge w(S)$ in any extension $w$. Conversely, if $x(S) < \overline{v}(S)$ for some $S$, the extension in which $S$ reaches its upper limit has $w(S) > x(S)$.

    **2.** If $x$ is in the core of an extension, it respects the known values. Conversely, if $x(S) \ge v(S)$ for every known $S$, add these inequalities over the groups in the best partition of any coalition $S$: the result is $x(S) \ge \underline{v}(S)$. So $x$ is in the core of $\underline{v}$, which is an extension. $\blacksquare$

The allocations of the first kind form the core of the upper game. This is the part of the agreement that does not depend on what is still unknown.

```python
from tucoopy.uncertainty import check_stability

check = check_stability(game, [40, 40, 20])
print(check.stable)      # sometimes
print(check.coalitions)  # [5, 6]
```

The division (40, 40, 20) is stable in some cases. Coalitions 5 (Ana and Caio) and 6 (Bia and Caio) decide the matter, so the list shows **which values are worth finding out**.

---

## Assuming more or finding out more

There are two ways to reduce the doubt. The first is to assume more. If the game is convex, Caio adds to Ana at most what Caio adds to Ana and Bia together, which is $100 - 60 = 40$. The unknown pairs are now worth at most 40, and the same division becomes stable in every case:

```python
convex = IncompleteGame(3, known, assume="convex")
print(check_stability(convex, [40, 40, 20]).stable)  # always
```

The second is to find out more. Suppose that Ana and Caio run a trial and earn 40. The method `reveal` adds this value to the game, and `shapley_bounds` shows the limits of the Shapley value of each player:

| What is known | Ana | Bia | Caio |
|---|---|---|---|
| Superadditive | 10 to 60 | 10 to 60 | 13.3 to 46.7 |
| Superadditive, and Ana and Caio earn 40 | 16.7 to 50 | 30 to 46.7 | 20 to 36.7 |
| Convex | 30 to 50 | 30 to 50 | 13.3 to 26.7 |
| Convex, and Ana and Caio earn 40 | 36.7 to 50 | 30 to 36.7 | 20 to 26.7 |

Try both in the drawing. The darker area has the divisions that are stable in every case, and the light one has those that depend on the missing values:

<div
  data-drawing="incomplete"
  data-game='{"players": ["Ana", "Bia", "Caio"], "v": {"Ana,Bia": 60, "Ana,Caio": null, "Bia,Caio": null, "Ana,Bia,Caio": 100}}'
></div>

The Shapley value is a weighted sum of the values of the coalitions, so each limit is the optimum of a linear program whose variables are the missing values.

!!! warning "The conclusion is as good as the assumption"
    The known values may contradict an assumption, and `has_extension` tells when they do. They cannot confirm it. Before assuming convexity, consider whether there is a reason for larger groups to make better use of each new member.

---

## Other kinds of uncertainty

Here, each value exists and is the same for everyone, but it was not measured. Other models answer other questions:

- **Interval games**: the value of each coalition is an interval, and so are the solutions (Branzei et al., 2010).
- **Stochastic games**: the value of each coalition depends on chance.
- **Private information**: each player knows something that the others do not, and coalitions decide based on that information (Ieong and Shoham, 2008).

Grabisch and Lorenzini (2026) compare the models of the last two kinds. For incomplete games in other classes, see Černý et al. (2024). The works cited are in the [references](../project/references.md).
