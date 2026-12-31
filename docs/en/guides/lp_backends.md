# Linear programming

Some methods of `tucoopy` solve linear programs (LP): the least core, the nucleolus, the modiclus, the bargaining
sets, the Bondareva-Shapley test of balancedness and several questions about polyhedra.

The solver is [HiGHS](https://highs.dev), an open-source project. It comes in a small package without other
dependencies than NumPy:

```bash
pip install "tucoopy[lp]"
```

If it is missing, the methods that need it raise `MissingOptionalDependencyError` and say what to install.

## Without a solver

For small games, [`exact_nucleolus`](../reference/solutions/exact.md) and `exact_prenucleolus` need no solver and
return fractions instead of rounded numbers. The Shapley value, the power indices and the test of whether an
allocation is in the core do not need one either.

## In the browser

`tucoopy` also runs in [Pyodide](https://pyodide.org), which is Python inside a web page. HiGHS is one of the packages
that Pyodide provides, so the installation is the same:

```js
const pyodide = await loadPyodide();
await pyodide.loadPackage("micropip");
await pyodide.runPythonAsync(`
  import micropip
  await micropip.install("tucoopy[lp]")
  from tucoopy import Game, nucleolus
`);
```

## Solve a problem of your own

All methods call the function `linprog_solve`, which you can also use. It minimizes a cost subject to inequalities,
equalities and bounds:

```py
from tucoopy.backends.lp import linprog_solve

res = linprog_solve(
    [2.0, 1.0],         # minimize 2x + y
    A_ub=[[-1.0, -1.0]],  # x + y >= 3, written with <=
    b_ub=[-3.0],
    bounds=(0, None),   # x, y >= 0
)
print(res.x.tolist(), res.fun)       # [0.0, 3.0] 3.0
print(res.ineqlin.marginals.tolist())  # [-1.0]
```

The dual value of a constraint (`marginals`) is the change of the cost when its right-hand side grows by one unit.

The result is a `LinprogResult`. If there is no solution, the function raises `LinprogFailure`; with
`require_success=False` it returns a result whose `success` is `False`. The dictionary `options` is passed to HiGHS,
for example `options={"time_limit": 10.0}`.
