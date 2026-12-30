# LP backends (SciPy vs PuLP)

Some `tucoopy` algorithms need to solve Linear Programming (LP) problems, for example:

- least-core / nucleolus / modiclus
- balancedness checks (Bondareva-Shapley)

These methods use a single adapter: `tucoopy.backends.lp.linprog_solve`.

## Options

### SciPy (recommended)

- Extra: `pip install "tucoopy[lp]"`
- Implementation: `scipy.optimize.linprog` (HiGHS)
- Best when you already have constraints in matrix form (`A_ub`, `A_eq`, ...), which is how `tucoopy` solvers are written.

### PuLP (alternative / fallback)

- Extra: `pip install "tucoopy[lp_alt]"`
- Implementation: a PuLP model solved by CBC (default)
- Useful if you cannot install SciPy, or if you later need MILP (integer/binary).

## How to choose

- Prefer SciPy for performance/robustness in continuous LP.
- Use PuLP when SciPy is not available or you need MILP (tucoopy does not use MILP today).

## Example

```py
from tucoopy.backends.lp import linprog_solve

res = linprog_solve(
    [1.0, 0.0],               # minimize x
    A_eq=[[1.0, 1.0]],         # x + y = 1
    b_eq=[1.0],
    bounds=[(0, None), (0, None)],
    backend="scipy",           # or "pulp"
)
print([float(xi) for xi in res.x])  # [0.0, 1.0]
```

## Backend selection and PuLP versions

The default `backend="auto"` uses SciPy when it is installed and falls back to PuLP.

PuLP 4 and later do not bundle a solver. `pip install "tucoopy[lp_alt]"` also installs CBC;
if you install PuLP on its own, use `pip install "pulp[cbc]"`.
