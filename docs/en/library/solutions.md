# Solutions (single allocations)

`tucoopy.solutions` returns one allocation per game. To pick one, see [Choosing a solution](../guides/choose_solution.md).

## Based on marginal contributions

- [`shapley_value`](../reference/solutions/shapley.md): with weighted and sampled variants
- [`banzhaf_value`](../reference/solutions/banzhaf.md): raw and normalized
- [`owen_value`](../reference/solutions/owen.md): players grouped in unions
- [`myerson_value`](../reference/solutions/myerson.md): cooperation limited by a graph

## Based on complaints (need an LP backend)

- [`nucleolus`, `prenucleolus`](../reference/solutions/nucleolus.md): with per-capita, proportional and disruption variants
- [`modiclus`](../reference/solutions/modiclus.md): needs a value for all $2^n$ coalitions

## Exact results and verification (no LP backend)

- [`exact_nucleolus`, `exact_prenucleolus`](../reference/solutions/exact.md): in fractions, without rounding errors
- [`verify_nucleolus`, `verify_prenucleolus`](../reference/solutions/kohlberg.md): check an allocation and show how to improve it

## Compromises

- [`tau_value`](../reference/solutions/tau.md): quasi-balanced games only
- [`gately_point`](../reference/solutions/gately.md): equal propensity to disrupt

## By name

- [`solve`](../reference/solutions/solve.md): calls a method given its name
