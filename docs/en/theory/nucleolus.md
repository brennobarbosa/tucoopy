# The nucleolus

The [least-core](set_solutions.md) minimizes the worst complaint. The nucleolus does not stop there: it minimizes the worst, then the second worst, and so on, until there is no choice left.

---

## Definition

For an imputation $x$, let $\theta(x)$ be the list of excesses $e(S,x) = v(S) - x(S)$ of all coalitions, in **decreasing** order. Compare lists as in a dictionary: at the first position where they differ, the smaller one wins.

!!! note "Definition"
    The **nucleolus** is the imputation $x$ for which $\theta(x)$ is lexicographically smallest. The **prenucleolus** does the same over all efficient allocations, without requiring $x_i \ge v(\{i\})$.

It is an egalitarian idea applied to coalitions: first improve the situation of the most dissatisfied one.

!!! abstract "Theorem (Schmeidler, 1969)"
    If the imputation set is non-empty, the nucleolus exists and is unique. If the core is non-empty, the nucleolus belongs to it.

??? note "Proof"
    **Existence.** The imputation set is compact and each coordinate of $\theta$ is continuous. Minimize the first coordinate, then the second over the set of minimizers, and so on. At each step the remaining set is compact and non-empty.

    **Uniqueness.** Suppose there are two minimizers $x \ne y$, with $\theta(x) = \theta(y)$, and let $z = \frac12(x+y)$, also an imputation. List the coalitions in the order of their excesses at $z$. Since $e(S,z) = \frac12 (e(S,x) + e(S,y))$, we have $\theta(z) = \frac12(a + b)$, where $a$ and $b$ are the entries of $\theta(x)$ and $\theta(y)$ rearranged in that order.

    A rearrangement is never lexicographically larger than the decreasing list. So $\theta(z)$ is at most $\theta(x)$, with equality only if $a = b = \theta(x)$. Since $x$ is a minimizer, equality holds. Then $e(S,x) = e(S,y)$ for every $S$. Taking $S = \{i\}$ gives $x = y$, a contradiction.

    **Core.** If there is some $x$ in the core, no excess at $x$ is positive. The largest excess at the nucleolus is no larger than that of $x$, so it is not positive either. $\blacksquare$

---

## By hand

Consider $v(\{1,2\})=60$, $v(\{1,3\})=40$, $v(\{2,3\})=20$, and $v(N)=100$, with single players worth 0.

**Step 1: the worst complaint.** The excesses of $\{1,2\}$ and $\{3\}$ are $60 - (x_1+x_2)$ and $-x_3$. They always add up to $60 - 100 = -40$, so the larger one is at least $-20$. The value $-20$ is attained with $x_3 = 20$ and $x_1 + x_2 = 80$.

**Step 2: the second worst.** With $x_3 = 20$ fixed, what remains is:

| Coalition | Excess |
|---|---|
| $\{1,3\}$ | $20 - x_1$ |
| $\{2,3\}$ | $-x_2$ |
| $\{1\}$ | $-x_1$ |
| $\{2\}$ | $-x_2$ |

The largest are $20 - x_1$ and $-x_2$. They are equal when $x_1 = x_2 + 20$. Since $x_1 + x_2 = 80$, we get $x = (50, 30, 20)$, with second level $-30$.

The drawing repeats these steps. Each round lowers the largest excess allowed, until no division would suit every coalition:

<div
  data-drawing="nucleolus"
  data-python-game="g"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 40, "23": 20, "123": 100}}'
></div>

The library's algorithm does the same: a sequence of linear programs, each fixing the coalitions that have reached their limit.

<div data-python data-packages="highspy" data-archive="/tucoopy/python/tucoopy.zip"></div>

```python
from tucoopy import Game
from tucoopy.solutions import nucleolus

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)
result = nucleolus(g)
print([round(xi, 6) for xi in result.x])  # [50.0, 30.0, 20.0]
print([round(level, 6) for level in result.levels])  # [-20.0, -30.0]
```

Change a value of the game, such as 60 to 80, and run the example again: the drawing above changes too.

---

## How to recognize the nucleolus

Checking the definition would require comparing $x$ with every other allocation. Kohlberg (1971) found a direct test that uses [balanced collections](balancedness.md).

!!! abstract "Theorem (Kohlberg's criterion, prenucleolus version)"
    Let $x$ be efficient and, for each $\alpha$, let $\mathcal{D}(\alpha, x)$ be the set of non-empty proper coalitions with $e(S,x) \ge \alpha$. Then $x$ is the prenucleolus if and only if every non-empty collection $\mathcal{D}(\alpha,x)$ is balanced.

The intuition: if the most dissatisfied coalitions form a balanced collection, any transfer that helps one of them hurts another. There is no way to improve.

In the example, with $x = (50, 30, 20)$:

- $\mathcal{D}(-20, x) = \{\{1,2\}, \{3\}\}$ is a partition, so it is balanced.
- $\mathcal{D}(-30, x)$ adds $\{1,3\}$, $\{2,3\}$, and $\{2\}$. It is balanced with weights $\frac12$ for $\{1,2\}$ and $\{1,3\}$, and $\frac14$ for $\{3\}$, $\{2,3\}$, and $\{2\}$.
- $\mathcal{D}(-50, x)$ contains all proper coalitions and is balanced.

The game is superadditive, and in that case the prenucleolus is individually rational and coincides with the nucleolus.

The library runs this test with `verify_nucleolus`. When the allocation is not the nucleolus, the answer includes the coalitions that can be helped and a transfer that helps all of them:

```python
from tucoopy.solutions import exact_nucleolus, verify_nucleolus

print(bool(verify_nucleolus(g, [50, 30, 20])))  # True

check = verify_nucleolus(g, [40, 30, 30])
print(check.coalitions, check.direction)  # [3] [1.0, 0.0, -1.0]
```

In the split $(40, 30, 30)$, coalition $\{1,2\}$, with mask 3, is the most dissatisfied. The suggested transfer takes from player 3 and gives to player 1.

The arithmetic uses rational numbers. If the allocation is also in fractions, like the one returned by `exact_nucleolus(g)`, use `tol=0`: the answer is then a proof, without any rounding error.

---

## The Talmud problem

A man dies owing 100, 200, and 300 to three creditors. The Talmud prescribes divisions that for centuries seemed to follow no single rule:

| Estate | Creditor of 100 | Creditor of 200 | Creditor of 300 |
|---|---|---|---|
| 100 | 33⅓ | 33⅓ | 33⅓ |
| 200 | 50 | 75 | 75 |
| 300 | 50 | 100 | 150 |

In the first case the division is equal, in the third it is proportional, and the second looks like a mystery. Aumann and Maschler (1985) showed that all three rows are the **nucleolus** of the corresponding [bankruptcy game](convex_games.md#where-they-appear):

```python
from tucoopy.games import bankruptcy_game

for estate in (100, 200, 300):
    x = nucleolus(bankruptcy_game(estate, [100, 200, 300])).x
    print(estate, [round(xi, 2) for xi in x])
# 100 [33.33, 33.33, 33.33]
# 200 [50.0, 75.0, 75.0]
# 300 [50.0, 100.0, 150.0]
```

Here is how the second row, with an estate of 200, comes out:

<div
  data-drawing="nucleolus"
  data-game='{"players": ["1", "2", "3"], "v": {"23": 100, "123": 200}}'
></div>

The explanation lies in another passage of the Talmud, about two people disputing a garment. Each concedes to the other the part they do not claim, and the disputed remainder is split in half. The divisions in the table are the only ones in which **every pair of creditors** shares what it received by this rule. It is the same idea of consistency as in [reduced games](reduced_games.md).

---

## Other properties

- It always belongs to the [kernel and the bargaining set](bargaining_set.md).
- It varies continuously with the values of $v$.
- **It is not monotonic.** If $v(N)$ increases and nothing else changes, some player may receive less. The Shapley value does not have this flaw.

### Variants

- **Per-capita nucleolus** (`per_capita_nucleolus`): divides the excess by the number of players in the coalition.
- **Proportional nucleolus** (`proportional_nucleolus`): divides the excess by $v(S)$.
- **Disruption nucleolus** (`disruption_nucleolus`): compares what the others would lose if the coalition left with what it would lose itself (Littlechild and Vaidya, 1976).
- **Prenucleolus** (`prenucleolus`): without the individual rationality requirement. It is the version characterized by axioms.
- **[Modiclus](modiclus.md)** (`modiclus`): lexicographically minimizes the differences $e(S,x) - e(T,x)$ between pairs of coalitions. It thus considers both what a coalition can achieve and what it can prevent (Sudhölter, 1997).
