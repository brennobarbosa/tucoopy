"""
# Modiclus.

The modiclus is a nucleolus-type solution concept defined by lexicographic minimization of pairwise excess differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..base.types import GameProtocol, require_tabular_game
from ..base.exceptions import InvalidGameError, NotSupportedError
from ._lexmin import AffineExcess, lexicographic_minimize

if TYPE_CHECKING:  # pragma: no cover
    from ..diagnostics.linprog_diagnostics import LinprogDiagnostics


@dataclass(frozen=True)
class ModiclusResult:
    """
    Result container for the modiclus computation.

    Attributes
    ----------
    x : list[float]
        Allocation vector (length `n_players`).
    levels : list[float]
        Sequence of lexicographic levels fixed during refinement. Each level is
        the optimal value of the auxiliary variable ``t`` in that round, i.e.
        the minimized maximum envy.
    tight_pairs : list[list[tuple[int, int]]] | None
        For each round, the list of ordered coalition pairs (S, T) that were
        tight at the optimum, meaning they achieved the maximum envy level
        (within tolerance).
    lp_rounds : list[LinprogDiagnostics] | None
        Optional solver diagnostics captured after each LP solve.

    Notes
    -----
    The modiclus is a nucleolus-type selection concept defined on **pairwise
    differences of excesses** (often interpreted as "maximum envy" across
    coalitions). This implementation mirrors the standard lexicographic LP
    refinement approach used for the nucleolus, but the constraints are indexed
    by ordered pairs (S, T) rather than coalitions S.
    """
    x: list[float]
    levels: list[float]
    tight_pairs: list[list[tuple[int, int]]] | None = None
    lp_rounds: list[LinprogDiagnostics] | None = None


def modiclus(
    game: GameProtocol,
    *,
    tol: float = 1e-9,
    max_rounds: int = 200,
    max_players: int = 12,
    require_complete: bool = True,
) -> ModiclusResult:
    """
    Compute the **modiclus** of a TU cooperative game.

    Definition
    ----------
    Let the excess of a coalition S under an allocation x be

    $$
    e(S, x) = v(S) - x(S),
    $$

    where $x(S) = \\sum_{i \\in S} x_i$.

    The modiclus is defined via the **envy** (difference of excesses) between two
    coalitions S and T:

    $$
    \\operatorname{envy}(S, T; x) = e(S, x) - e(T, x)
                                 = (v(S) - x(S)) - (v(T) - x(T)).
    $$

    The modiclus is the allocation x (typically over the **pre-imputation set**)
    that lexicographically minimizes the vector of envies over all ordered pairs
    $(S, T)$ with $S \\ne T$, sorted from largest to smallest.

    Algorithm
    ---------
    This implementation follows a nucleolus-style **lexicographic LP refinement**:

    1. Solve an LP minimizing the maximum envy over all remaining pairs (S, T).
    2. Identify *tight* pairs that achieve the maximum envy (within tolerance).
    3. Promote to equality constraints the pairs whose envy is the same at every
       optimum (certified by a positive dual multiplier).
    4. Repeat until x is uniquely determined or no pairs remain.

    Parameters
    ----------
    game
        TU game.
    tol
        Numerical tolerance for tightness detection and for snapping tiny
        optimal levels to 0.
    max_rounds
        Maximum number of lexicographic refinement rounds.
    max_players
        Safety cap. The number of envy constraints scales as
        $O((2^n)^2)$, so the problem becomes large very quickly.
    require_complete
        If True, require a complete characteristic function (all ``2^n`` coalition
        values explicitly present in ``game.v``). If False, missing coalitions are
        treated as value 0 via ``game.value``.

    Returns
    -------
    ModiclusResult
        Allocation, lexicographic envy levels, and optional diagnostics.

    Notes
    -----
    - This implementation enforces **efficiency** only (pre-imputation set):
      $\\sum_i x_i = v(N)$. It does *not* enforce individual rationality.
    - The modiclus is sensitive to the set of coalitions considered; here we
      follow Sudholter's definition and use all ordered pairs of coalitions
      S, T of N, S != T, including the empty and the grand coalition (whose
      excess is 0).
    - Requires SciPy/HiGHS at runtime (`pip install "tucoopy[lp]"`).

    References
    ----------
    Sudholter, P. (1997). The modified nucleolus: properties and
    axiomatizations. International Journal of Game Theory, 26(2), 147-182.
    """
    n = game.n_players
    if n > int(max_players):
        raise NotSupportedError(f"modiclus is exponential; requires n<={max_players} (got n={n})")

    if require_complete:
        expected = 1 << n
        tabular = require_tabular_game(game, context="modiclus")
        if len(tabular.v) < expected or any(int(m) not in tabular.v for m in range(expected)):
            raise InvalidGameError("modiclus requires a complete characteristic function (2^n coalition values)")

    v = [float(game.value(S)) for S in range(1 << n)]
    excesses: list[AffineExcess[tuple[int, int]]] = []
    for S in range(1 << n):
        for T in range(1 << n):
            if S == T:
                continue
            coeffs = tuple(float((S >> i) & 1) - float((T >> i) & 1) for i in range(n))
            excesses.append(AffineExcess(label=(S, T), const=v[S] - v[T], coeffs=coeffs))

    res = lexicographic_minimize(
        excesses,
        n=n,
        total=float(game.value(game.grand_coalition)),
        tol=tol,
        max_rounds=max_rounds,
        context="modiclus",
    )
    return ModiclusResult(
        x=res.x,
        levels=res.levels or [0.0],
        tight_pairs=res.tight or None,
        lp_rounds=res.lp_rounds or None,
    )


__all__ = ["ModiclusResult", "modiclus"]
