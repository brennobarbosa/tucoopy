"""
# Set-valued (geometric) solution concepts for cooperative games.

The `tucoopy.geometry` package groups **set-valued** objects such as:

- `Core`, `EpsilonCore`, `LeastCore`,
- `ImputationSet`, `PreImputationSet`,
- `CoreCover`, `ReasonableSet`, and `WeberSet`.

Many objects expose a polyhedral representation via a ``.poly`` property when
appropriate. Heavy computations (vertex enumeration, projections) are intended
for small $n$ and are guarded by explicit limits in `tucoopy.base.config`.

Examples
--------
Compute the core of a small 3-player game and check membership:

>>> from tucoopy import Game
>>> from tucoopy.geometry import Core
>>> g = Game.from_coalitions(n_players=3, values={
...     0:0, 1:1, 2:1.2, 3:2.8,
...     4:0.8, 5:2.2, 6:2.0,
...     7:4.0,
... })
>>> core = Core(g)
>>> core.contains([1.5, 1.5, 1.0])
True
"""

from .core_set import Core, core_polyhedron
from .imputation_set import (
    ImputationProjection,
    ImputationSet,
    PreImputationSet,
    imputation_lower_bounds,
    project_to_imputation,
)
from .epsilon_core_set import EpsilonCore
from .weber_set import WeberSet, marginal_vector, mean_marginal_vector, weber_marginal_vectors, weber_sample
from .core_cover_set import CoreCover
from .reasonable_set import ReasonableSet
from .bargaining_set import BargainingCheckResult, BargainingSet, Objection
from .polyhedron import PolyhedralSet
from .least_core_set import (
    LeastCore,
    LeastCorePointResult,
    LeastCoreResult,
    least_core,
    least_core_epsilon_star,
    least_core_point,
)
from .kernel_set import (
    KernelCheckResult,
    KernelResult,
    KernelSet,
    PairSurplusDiagnostics,
    PreKernelCheckResult,
    PreKernelResult,
    PreKernelSet,
    kernel,
    prekernel,
)
from .mas_colell_set import CoalitionObjection, MasColellBargainingSet, MasColellCheckResult
from .projection import allocation_to_barycentric_imputation, project_allocation
from .sampling import sample_imputation_set

__all__ = [
    "Core",
    "core_polyhedron",
    "PolyhedralSet",
    "imputation_lower_bounds",
    "project_to_imputation",
    "ImputationProjection",
    "PreImputationSet",
    "ImputationSet",
    "EpsilonCore",
    "marginal_vector",
    "mean_marginal_vector",
    "weber_marginal_vectors",
    "weber_sample",
    "WeberSet",
    "ReasonableSet",
    "CoreCover",
    "LeastCore",
    "LeastCoreResult",
    "LeastCorePointResult",
    "least_core",
    "least_core_point",
    "least_core_epsilon_star",
    "PreKernelSet",
    "PreKernelResult",
    "PreKernelCheckResult",
    "prekernel",
    "KernelSet",
    "KernelResult",
    "KernelCheckResult",
    "PairSurplusDiagnostics",
    "kernel",
    "allocation_to_barycentric_imputation",
    "project_allocation",
    "sample_imputation_set",
    "BargainingSet",
    "BargainingCheckResult",
    "Objection",
    "MasColellBargainingSet",
    "MasColellCheckResult",
    "CoalitionObjection",
]
