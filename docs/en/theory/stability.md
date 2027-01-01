# Stability: blocking and the core

So far, we described the imputation set: divisions that use all the value and guarantee that nobody is worse off than acting alone.

But one essential question remains.

Even if a division looks reasonable, is it **sustainable**?

That is:

> Is there some group of players that would prefer to leave the grand coalition and make a deal on its own?

This is the central idea behind **stability** in cooperative games.

---

## The idea of "deviation" in cooperative games

Consider an imputation $x \in \mathbb{R}^n$.
It says how much each player receives when everyone cooperates.

Now take a coalition $S \subseteq N$. This group knows that, if it breaks away, it can generate $v(S)$.

The question is: can they split $v(S)$ **among themselves** in a way that makes **everyone in $S$ strictly better** than under $x$?

If yes, then $x$ is not sustainable: that group has an incentive to break the agreement.

---

## Total payoff of a coalition

Given a vector $x$, we write the total payoff that $x$ gives to a coalition $S$ as

$$
x(S) := \sum_{i\in S} x_i.
$$

This notation is useful because the coalition compares "what it gets under the current agreement" with "what it can guarantee on its own".

---

## Blocking

We say a coalition $S$ can **block** an imputation $x$ if it can secure enough value to improve the situation of everyone within $S$.

A simple (and widely used) sufficient condition for that is:

$$
v(S) > x(S).
$$

!!! tip "Interpretation"
    Group $S$ can generate more than it is receiving under the current agreement, so it has "slack" to propose an alternative deal that benefits its members.

> If there exists some $S$ that blocks $x$, then $x$ is not stable: a coalitional deviation is plausible.

---

## The core

The **core** is the set of imputations that **cannot be blocked by any coalition**.

In practical terms: these are divisions where *no one*, in any group, has an incentive to abandon the agreement.

Mathematically, the core is the set of allocations $x$ such that:

$$
\sum_{i \in N} x_i = v(N)
\quad\text{and}\quad
x(S) \ge v(S)\; \text{for all } S \subseteq N.
$$

The condition $x(S) \ge v(S)$ says:

> "any coalition $S$ already receives at least what it could guarantee on its own".

---

## With two players: BATNA and ZOPA

The simplest case is well known in negotiation courses. Ana and Bia can open a company and earn 100 together. Without an agreement, Ana earns 40 in another job and Bia earns 20. This alternative is what they call the **BATNA**, the best alternative to a negotiated agreement (Fisher and Ury, 1981). In a game, it is the value of the player alone: $v(\{1\}) = 40$ and $v(\{2\}) = 20$.

Ana accepts any agreement that pays at least 40, and Bia any that pays at least 20. The agreements that suit both, in which Ana receives from 40 to 80, are the **ZOPA**, the zone of possible agreement. It is exactly the core of the game.

<div
  data-drawing="negotiation"
  data-game='{"players": ["Ana", "Bia"], "v": {"Ana": 40, "Bia": 20, "Ana,Bia": 100}}'
></div>

If $v(\{1\}) + v(\{2\}) > v(\{1,2\})$, there is no ZOPA, and the core is empty. Otherwise, there is a gain of $v(\{1,2\}) - v(\{1\}) - v(\{2\})$ to share. Dividing it equally gives the middle of the ZOPA, which is at the same time the [Shapley value](shapley_value.md) and the [nucleolus](nucleolus.md).

??? example "And in a sale?"
    Ana has an offer of 300 for a bicycle, and Bia can buy an equal one for 500. If Ana sells to Bia at price $p$, Ana receives $p$ and Bia saves $500 - p$. The game is $v(\{1\}) = 300$, $v(\{2\}) = 0$, and $v(\{1,2\}) = 500$, and its core is $300 \le p \le 500$.

With three or more players there is something new: groups also have alternatives. The core takes all of them into account.

---

## A geometric view (the 3-player case)

When $n=3$, the imputation set is a triangle (as you saw earlier).
Each constraint of the form

$$
x(S) \ge v(S)
$$

becomes a **half-plane** cutting that triangle.

The core is simply the **intersection** of all those cuts.

That is why it is often a smaller polygon[^1] inside the triangle -- and sometimes... it may not exist at all.

[^1]: In higher dimensions we call it a polytope: an intersection of half-spaces.

The green area is the core. Drag the point out of it to see which group would leave, or change the values to see the core shrink:

<div
  data-drawing="core"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 120}}'
></div>

---

## An important fact: the core can be empty

Even when the grand coalition generates a lot of value, it can happen that there is no imputation that simultaneously satisfies all constraints $x(S) \ge v(S)$.

Intuitively, this happens when "partial" coalitions are too strong: there is always some group that can demand more than the current agreement can offer without violating another constraint.

When the core is empty, we need other, more flexible notions of stability -- such as the **least-core** and the **nucleolus**.

(And this is where the theory starts getting really interesting.)

---

## Two examples: when the core exists, and when it does not

Two games with three players. Only the value of the grand coalition changes, and that is enough to change everything.

### A non-empty core

$$
\begin{aligned}
v(\{1\}) &= v(\{2\}) = v(\{3\}) = 0, \\
v(\{1,2\}) &= v(\{1,3\}) = v(\{2,3\}) = 60, \\
v(\{1,2,3\}) &= 100.
\end{aligned}
$$

<div
  data-drawing="core"
  data-python-game="g"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 100}}'
></div>

An imputation is in the core if it adds up to 100 and gives every pair at least 60. These three inequalities cut the triangle of imputations but do not destroy it. For example, $x = (40, 30, 30)$ is in the core, and so are its permutations.

No player alone has a complaint, no pair can offer something better to both of its members, and the grand coalition is stable.

The library checks these conditions and finds the corners of the core:

```python
from tucoopy import Game
from tucoopy.geometry import Core

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): 100.0},
)
print(Core(g).contains([40, 30, 30]))  # True
print(Core(g).contains([60, 20, 20]))  # False
print([[round(xi, 6) for xi in x] for x in sorted(Core(g).vertices())])
# [[20.0, 40.0, 40.0], [40.0, 20.0, 40.0], [40.0, 40.0, 20.0]]
```

In the second split, players 2 and 3 receive 40 together and are worth 60. Now change the 100 to 80 and run the example again: the list of corners becomes empty, and the drawing above loses its green area. The next example explains why.

### An empty core

Now let $v(\{1,2,3\}) = 80$ and keep everything else. The pairs are worth the same as before, but there is less to share.

<div
  data-drawing="core"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 80}}'
></div>

Adding up the three pair constraints gives

$$
2(x_1+x_2+x_3) \ge 180
\quad\Rightarrow\quad
x_1+x_2+x_3 \ge 90,
$$

but efficiency requires $x_1+x_2+x_3 = 80$. No point satisfies everything: giving more to one pair takes too much from the third player, who would then rather join another pair.

This does not mean that the game is badly modeled, only that the core asks for too much here.

### What we learn

1. The core is a **very strong** notion of stability.
2. Even simple games may have an empty core.

When no imputation is perfectly stable, we can still ask **how unstable** each one is. That is the subject of [ε-core and least-core](set_solutions.md).

There is also an exact test for whether the core is empty: the [Bondareva–Shapley theorem](balancedness.md).
