# Numerical tolerances

Computers store most decimal numbers with a small rounding error. In Python, for example, `0.1 + 0.2` is not exactly `0.3`. For this reason, functions that compare payoffs with the values of a game accept a tolerance, the `tol` parameter.

## What `tol` means

The tolerance is an absolute amount, **in the same unit as the values of the game**. If the game is in dollars, `tol=0.01` accepts differences of up to one cent.

The default, `1e-9` in most functions, only absorbs rounding errors. Raise it when the allocation itself was rounded. Splitting 100 equally among three players, with two decimal places, leaves one cent out:

```py
from tucoopy import Game
from tucoopy.diagnostics import is_efficient
from tucoopy.geometry import Core

g = Game.from_coalitions(n_players=3, values={7: 100.0})
x = [33.33, 33.33, 33.33]

is_efficient(g, x)            # False: the payoffs add up to 99.99
is_efficient(g, x, tol=0.02)  # True
Core(g).contains(x, tol=0.02)  # True
```

## Games with large values

Rounding errors grow with the size of the numbers. Around one billion, a sum may be off by `1e-7`, which is more than the default tolerance. The library therefore adds to `tol` a small margin, proportional to the size of the values:

$$
\text{margin} = \text{tol} + 10^{-11} \cdot \text{scale}.
$$

Here, "scale" is the largest absolute value involved in the comparison. In a game with values around $10^9$, the margin is about $0.01$. In a game with values around $100$, it is about $10^{-9}$ and makes no practical difference.

With `tol=0` there is no margin and the comparison is exact. This is only useful when all numbers are integers or sums of powers of two:

```py
h = Game.from_coalitions(n_players=2, values={3: 0.3})

is_efficient(h, [0.1, 0.2])         # True
is_efficient(h, [0.1, 0.2], tol=0)  # False: 0.1 + 0.2 is slightly more than 0.3
```

## Games with very small values

The margin only makes the tolerance larger. If all values of the game are close to `tol` or smaller, every comparison succeeds, and the answers mean nothing. In that case, change the unit of the game (for example, from millions to thousands) or pass a smaller `tol`.

## Methods based on linear programming

The nucleolus, the least-core, the modiclus and the balancedness test use a linear programming solver, which has its own tolerances, usually around `1e-7`. Before calling the solver, `tucoopy` divides the data by a power of two so that the largest number is close to 1. The precision of the result is therefore relative to the size of the game, and changing the unit does not change the solution.

In practice the results are usually much more accurate than that, but do not expect more than 7 correct digits. When checking the result of one of these methods, use a `tol` that takes this into account.

## Default values

| Where | Default `tol` |
|---|---:|
| Most functions, sets and polyhedra | `1e-9` |
| Kernel, prekernel and bargaining set | `1e-8` |
| Sampling of the imputation set | `1e-12` |

The constants are in [`tucoopy.base.config`](../reference/base/config.md), and the margin is computed by [`tucoopy.base.tolerance`](../reference/base/tolerance.md).
