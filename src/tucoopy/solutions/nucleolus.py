"""
# Nucleolus and pre-nucleolus.

This module implements lexicographic LP refinement for the nucleolus (and pre-nucleolus).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from ..base.tolerance import game_margin
from ..base.types import GameProtocol
from ..base.coalition import all_coalitions
from ..base.exceptions import InvalidGameError, InvalidParameterError
from ._lexmin import AffineExcess, lexicographic_minimize
from .tau import utopia_payoff

if TYPE_CHECKING:  # pragma: no cover
    from ..diagnostics.linprog_diagnostics import LinprogDiagnostics


def _default_excess(S: int, xS: float, game: GameProtocol) -> float:
    """
    Default coalition excess used in the nucleolus procedures.

    The coalition excess is defined as

    $$
    e(S, x) = v(S) - x(S),
    $$

    where:

    - $v(S)$ is the worth of coalition $S$,
    - $x(S) = \\sum_{i \\in S} x_i$ is the payoff allocated to $S$.

    This is the classical notion of excess used in the definitions of the
    pre-nucleolus and nucleolus.

    Parameters
    ----------
    S
        Coalition mask.
    xS
        Current allocation sum over the coalition.
    game
        TU game.

    Returns
    -------
    float
        The excess value $e(S, x)$.
    """
    return float(game.value(S) - xS)


@dataclass(frozen=True)
class NucleolusResult:
    """
    Result container for the nucleolus / pre-nucleolus computation.

    Attributes
    ----------
    x : list[float]
        Allocation vector (length `n_players`).
    levels : list[float]
        Sequence of epsilon levels fixed during the lexicographic minimization.
        Each entry corresponds to the maximum excess minimized at that round.
    tight_sets : list[list[int]] | None
        For each round, the list of coalitions that were tight (achieved the
        maximum excess) at that level.
    lp_rounds : list[LinprogDiagnostics] | None
        Optional diagnostics from each LP solve (HiGHS / SciPy).
    """

    x: list[float]
    # Sequence of epsilon levels fixed during the lexicographic minimization.
    levels: list[float]
    # Optional per-round diagnostics: tight coalitions achieving the max excess.
    tight_sets: list[list[int]] | None = None
    # Optional per-round solver diagnostics (SciPy/HiGHS).
    lp_rounds: list[LinprogDiagnostics] | None = None


def _affine_excesses(
    game: GameProtocol,
    excess: Callable[[int, float, GameProtocol], float],
) -> list[AffineExcess[int]]:
    """
    Express ``excess(S, x(S), game)`` as ``const - slope * x(S)`` for every proper coalition.

    Coalitions whose excess does not depend on ``x`` are skipped: a constant
    cannot influence the lexicographic comparison.
    """
    n = game.n_players
    out: list[AffineExcess[int]] = []
    for S in all_coalitions(n):
        if S == 0 or S == game.grand_coalition:
            continue
        e0 = float(excess(S, 0.0, game))
        slope = e0 - float(excess(S, 1.0, game))
        e2 = float(excess(S, 2.0, game))
        if abs(e2 - (e0 - 2.0 * slope)) > 1e-9 * max(1.0, abs(e0), abs(slope)):
            raise InvalidParameterError("excess must be an affine function of x(S)")
        if slope == 0.0:
            continue
        coeffs = tuple(slope if S & (1 << i) else 0.0 for i in range(n))
        out.append(AffineExcess(label=int(S), const=e0, coeffs=coeffs))
    return out


def _solve(
    game: GameProtocol,
    *,
    excess: Callable[[int, float, GameProtocol], float] | None,
    lower_bounds: list[float] | None,
    tol: float,
    max_rounds: int,
    context: str,
) -> NucleolusResult:
    res = lexicographic_minimize(
        _affine_excesses(game, excess or _default_excess),
        n=game.n_players,
        total=float(game.value(game.grand_coalition)),
        lower_bounds=lower_bounds,
        tol=tol,
        max_rounds=max_rounds,
        context=context,
    )
    return NucleolusResult(
        x=res.x,
        levels=res.levels,
        tight_sets=res.tight,
        lp_rounds=res.lp_rounds or None,
    )


def prenucleolus(
    game: GameProtocol,
    *,
    tol: float = 1e-9,
    max_rounds: int = 200,
    excess: Callable[[int, float, GameProtocol], float] | None = None,
) -> NucleolusResult:
    """
    Compute the **pre-nucleolus** of a TU cooperative game.

    The pre-nucleolus is defined as the allocation that lexicographically
    minimizes the vector of coalition excesses:

    $$
    e(S, x) = v(S) - x(S),
    $$

    ordered from largest to smallest.

    Generalized excess
    ------------------
    This implementation supports a **generalized notion of excess** through
    the ``excess`` parameter. Instead of the classical excess, one may supply
    a custom function

    ``excess(S, xS, game)``

    allowing the algorithm to minimize lexicographically any transformed
    excess such as:

    - per-capita excess: $\\frac{v(S)-x(S)}{|S|}$,
    - proportional excess: $\\frac{v(S)-x(S)}{v(S)}$,
    - disruption-based excess, etc.

    This turns the routine into a generic **lexicographic excess minimization
    engine**.

    Algorithm
    ---------
    The method follows the standard lexicographic LP refinement:

    1. Solve an LP minimizing the maximum excess over all coalitions.
    2. Identify coalitions that achieve this maximum excess (tight sets).
    3. Fix, as equality constraints, those whose excess is the same at every optimum
       (certified by a positive dual multiplier).
    4. Repeat on the reduced problem.

    Parameters
    ----------
    game : GameProtocol
        TU game.
    tol : float, default=1e-9
        Numerical tolerance for tightness detection.
    max_rounds : int, default=200
        Maximum number of lexicographic refinement rounds.
    excess : callable, optional
        Custom excess function ``excess(S, xS, game)``. It must be affine in ``xS``
        (all the examples above are); otherwise `InvalidParameterError` is raised.

    Returns
    -------
    NucleolusResult
        Allocation, epsilon levels, and optional diagnostics.

    Notes
    -----
    - Only **efficiency** is enforced (no individual rationality).
    - The result may lie outside the imputation set.
    - Requires SciPy/HiGHS at runtime (`pip install "tucoopy[lp]"`).
    - The algorithm terminates when the solution is uniquely determined
      by the accumulated tight constraints.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.solutions import prenucleolus
    >>> [round(v, 4) for v in prenucleolus(g).x]
    [60.0, 40.0, 20.0]
    """
    return _solve(game, excess=excess, lower_bounds=None, tol=tol, max_rounds=max_rounds, context="prenucleolus")


def nucleolus(
    game: GameProtocol,
    *,
    tol: float = 1e-9,
    max_rounds: int = 200,
    excess: Callable[[int, float, GameProtocol], float] | None = None,
) -> NucleolusResult:
    """
    Compute the **nucleolus** of a TU cooperative game.

    The nucleolus is the allocation in the **imputation set** that
    lexicographically minimizes coalition excesses:

    $$
    e(S, x) = v(S) - x(S),
    $$

    from largest to smallest.

    Generalized excess
    ------------------
    As in ``prenucleolus``, this implementation supports a **generalized
    excess function** through the ``excess`` parameter, allowing the computation
    of several nucleolus variants (per-capita, proportional, disruption-based, etc.)
    without modifying the core algorithm.

    Individual rationality
    ----------------------
    In addition to efficiency, this version enforces

    $$
    x_i \\ge v(\\{i\\}) \\quad \\text{for all players } i,
    $$

    restricting the solution to the imputation set.

    Parameters
    ----------
    game : GameProtocol
        TU game.
    tol : float, default=1e-9
        Numerical tolerance for tightness detection.
    max_rounds : int, default=200
        Maximum number of lexicographic refinement rounds.
    excess : callable, optional
        Custom excess function ``excess(S, xS, game)``. It must be affine in ``xS``
        (all the examples above are); otherwise `InvalidParameterError` is raised.

    Returns
    -------
    NucleolusResult
        Allocation, epsilon levels, and optional diagnostics.

    Raises
    ------
    InvalidGameError
        If the imputation set is empty, i.e.
        $\\sum_i v(\\{i\\}) > v(N)$.

    Notes
    -----
    - The nucleolus always lies in the imputation set.
    - It is one of the most important solution concepts in cooperative
      game theory due to its strong stability properties.
    - Requires SciPy/HiGHS at runtime (`pip install "tucoopy[lp]"`).
    - The algorithm terminates when enough tight coalitions determine
      the allocation uniquely.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.solutions import nucleolus
    >>> [round(v, 4) for v in nucleolus(g).x]
    [60.0, 40.0, 20.0]
    """
    lb = [float(game.value(1 << i)) for i in range(game.n_players)]
    vN = float(game.value(game.grand_coalition))
    if sum(lb) > vN + game_margin(game, tol):
        raise InvalidGameError("nucleolus undefined: imputation set is empty (sum v({i}) > v(N))")
    return _solve(game, excess=excess, lower_bounds=lb, tol=tol, max_rounds=max_rounds, context="nucleolus")


def per_capita_nucleolus(game: GameProtocol) -> NucleolusResult:
    """
    Per-capita nucleolus.

    Minimizes the lexicographic vector of

    $$e_{pc}(S, x) = \\frac{v(S) - x(S)}{|S|}.$$

    """

    def excess(S: int, xS: float, game: GameProtocol) -> float:
        k = int(S).bit_count()
        return (game.value(S) - xS) / float(k)

    return prenucleolus(game, excess=excess)


def proportional_nucleolus(game: GameProtocol) -> NucleolusResult:
    """
    Proportional nucleolus.

    This solution minimizes the lexicographic vector of
    **relative (proportional) excesses**:

    $$
    e_{prop}(S, x) = \\frac{v(S) - x(S)}{v(S)}.
    $$

    Coalitions are evaluated by how large their dissatisfaction is
    *relative to their own worth*.

    Notes
    -----
    - Coalitions with larger worth are normalized accordingly.
    - Common in bankruptcy and allocation problems where proportional
      dissatisfaction is more meaningful than absolute dissatisfaction.
    - Coalitions with $v(S)=0$ are ignored (excess defined as 0).

    Returns
    -------
    NucleolusResult
        Allocation and diagnostic information.
    """
    def excess(S: int, xS: float, game: GameProtocol) -> float:
        vS = game.value(S)
        if vS == 0.0:
            return 0.0
        return (vS - xS) / vS

    return prenucleolus(game, excess=excess)


def disruption_nucleolus(game: GameProtocol) -> NucleolusResult:
    """
    Disruption nucleolus.

    This variant minimizes the lexicographic vector of **disruption ratios**:

    $$
    e_{dis}(S, x) = \\frac{v(S) - x(S)}{M(S)},
    $$

    where $M$ is the utopia payoff vector and

    $$
    M(S) = \\sum_{i \\in S} M_i.
    $$

    Interpretation
    --------------
    The excess of a coalition is scaled by its *utopia potential*.
    Coalitions that could potentially demand more (high utopia value)
    are weighted accordingly.

    Notes
    -----
    - Closely related to the concept of *propensity to disrupt*.
    - Used in bargaining and stability analyses.
    - When all utopia payoffs are equal, excesses are divided by a multiple of the
      coalition size, as in the per-capita nucleolus.

    Returns
    -------
    NucleolusResult
        Allocation and diagnostic information.
    """
    M = utopia_payoff(game)

    def excess(S: int, xS: float, game: GameProtocol) -> float:
        MS = 0.0
        for i in range(game.n_players):
            if S & (1 << i):
                MS += M[i]
        if MS == 0.0:
            return 0.0
        return (game.value(S) - xS) / MS

    return prenucleolus(game, excess=excess)


__all__ = [
    "NucleolusResult",
    "prenucleolus",
    "nucleolus",
    "per_capita_nucleolus",
    "proportional_nucleolus",
    "disruption_nucleolus",
]
