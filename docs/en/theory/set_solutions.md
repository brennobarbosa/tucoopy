# Relaxing stability: from the ε-core to the least-core

When the core is empty, no imputation is perfectly stable. That does not make all divisions equally bad: some create small incentives to deviate, others create enormous ones.

Instead of demanding absolute stability, we can allow some slack.

---

## A common tolerance

The core requires $x(S) \ge v(S)$ for every coalition. The **$\varepsilon$-core** accepts efficient allocations in which each non-empty proper coalition may fall short by at most $\varepsilon$:

$$
x(N) = v(N),
\qquad
x(S) \ge v(S) - \varepsilon
\quad \text{for all } \emptyset \ne S \subsetneq N.
$$

- With $\varepsilon = 0$ this is the core.
- As $\varepsilon$ grows, the set grows. For three players, each line $x(S) = v(S)$ moves outwards.
- For a large enough $\varepsilon$ the set is never empty, but tolerating large deviations means little.

So the useful question is not whether some $\varepsilon$-core is non-empty, but **which tolerance is the smallest one that works**.

---

## The least-core

Shrink $\varepsilon$ until the set is about to become empty. The smallest value for which it is still non-empty is $\varepsilon^*$, and the corresponding set is the **least-core**:

$$
\varepsilon^* = \min_{x(N) = v(N)} \; \max_{\emptyset \ne S \subsetneq N} \bigl( v(S) - x(S) \bigr).
$$

The sign of $\varepsilon^*$ tells whether the core is empty:

| $\varepsilon^*$ | Core | Meaning |
|---|---|---|
| positive | empty | the unavoidable instability of the game |
| zero | non-empty, but with no slack | the least-core is the core |
| negative | non-empty | every coalition can get strictly more than its value, and the least-core is the most stable part of the core |

!!! example
    Three players, single players worth 0 and each pair worth 60.

    - With $v(N) = 80$, $\varepsilon^* = 20/3$: the core is empty.
    - With $v(N) = 100$, $\varepsilon^* = -20/3$: the core is a triangle, and the least-core is its center.

```python
from tucoopy import Game
from tucoopy.geometry import Core, LeastCore

for total in (80.0, 100.0):
    g = Game.from_coalitions(
        n_players=3,
        values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): total},
    )
    print(total, len(Core(g).vertices()), round(LeastCore(g).epsilon, 3))
# 80.0 0 6.667
# 100.0 3 -6.667
```

In the drawing, the tolerance goes down until a single point is left, in the game with $v(N) = 80$. It never reaches zero, because the core is empty:

<div
  data-drawing="nucleolus"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 80}}'
></div>

---

## What is still undecided

The least-core is a **set**: sometimes a point, sometimes a segment or a polygon. It controls the worst complaint and says nothing about the others.

The **nucleolus** finishes the job. Among the allocations with the smallest worst complaint, it minimizes the second worst, then the third, and so on until a single allocation is left. See [The nucleolus](nucleolus.md).
