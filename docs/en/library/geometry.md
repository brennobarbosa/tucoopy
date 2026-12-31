# Geometry (sets of allocations)

`tucoopy.geometry` represents solutions that are sets. Most classes offer `contains`, `vertices` and sampling.

## Stability

- [`Core`](../reference/geometry/core_set.md): no coalition gains by leaving
- [`EpsilonCore`](../reference/geometry/epsilon_core_set.md): the core with a tolerance
- [`LeastCore`](../reference/geometry/least_core_set.md): the smallest tolerance that leaves a solution
- [`KernelSet`, `PreKernelSet`](../reference/geometry/kernel_set.md): balanced threats between pairs of players
- [`BargainingSet`](../reference/geometry/bargaining_set.md): every objection of a player against another has a counterobjection
- [`MasColellBargainingSet`](../reference/geometry/mas_colell_set.md): every objection of a coalition has an answer from another coalition

## Reference sets

- [`ImputationSet`, `PreImputationSet`](../reference/geometry/imputation_set.md): efficient allocations, with or without individual rationality
- [`CoreCover`](../reference/geometry/core_cover_set.md): between minimal rights and utopia payoffs
- [`ReasonableSet`](../reference/geometry/reasonable_set.md): nobody gets more than their largest contribution
- [`WeberSet`](../reference/geometry/weber_set.md): convex hull of the marginal vectors

## Tools

- [`PolyhedralSet`](../reference/geometry/polyhedron.md): the polyhedron behind these sets
- [`sample_imputation_set`](../reference/geometry/sampling.md): random points
- [`project_allocation`](../reference/geometry/projection.md): coordinates for plotting
