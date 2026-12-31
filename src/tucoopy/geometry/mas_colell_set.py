"""
# Mas-Colell bargaining set.

In the bargaining set of Davis and Maschler (`tucoopy.geometry.bargaining_set`), one player
objects against another. In the one of Mas-Colell (1989), a coalition objects against the
allocation as a whole, and any other coalition may answer, even with members of the first.

Examples
--------
Three partners share 60, and any two of them can get the 60 without the third:

>>> from tucoopy import Game
>>> from tucoopy.geometry import BargainingSet, MasColellBargainingSet
>>> g = Game.from_coalitions(n_players=3, values={3: 60, 5: 60, 6: 60, 7: 60})
>>> x = [10.0, 25.0, 25.0]
>>> BargainingSet(g).contains(x), MasColellBargainingSet(g).contains(x)
(False, True)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..base._checks import check_max_players
from ..base.config import DEFAULT_BARGAINING_TOL
from ..base.tolerance import game_margin
from ..base.coalition import Coalition, players
from ..base.types import GameProtocol
from ._objections import cheapest_gains, excesses
from .imputation_set import PreImputationSet


@dataclass(frozen=True)
class CoalitionObjection:
    """
    Objection of a coalition that no other coalition can answer.

    Attributes
    ----------
    coalition
        Coalition $P$ that objects.
    y
        What each member of $P$ would receive, with $y(P) = v(P)$. Players outside $P$ have 0.
    """

    coalition: Coalition
    y: list[float]


@dataclass(frozen=True)
class MasColellCheckResult:
    """
    Result of a membership check in the Mas-Colell bargaining set.

    Attributes
    ----------
    in_set
        True if every objection has a counterobjection.
    witness
        An objection without a counterobjection. It is None if `in_set` is True or if the
        allocation is not efficient.
    """

    in_set: bool
    witness: CoalitionObjection | None = None


@dataclass(frozen=True)
class MasColellBargainingSet:
    """
    Mas-Colell bargaining set (membership test).

    Let $x$ be an efficient allocation.

    - An **objection** is a pair $(P, y)$ with $y(P) = v(P)$ and $y_i \\ge x_i$ for all $i \\in P$,
      with at least one strict inequality.
    - A **counterobjection** is a pair $(Q, z)$ with $z(Q) = v(Q)$, $z_i \\ge y_i$ for all
      $i \\in P \\cap Q$ and $z_i \\ge x_i$ for all $i \\in Q \\setminus P$, with at least one strict
      inequality.

    The set has the efficient allocations at which every objection has a counterobjection. They do
    not have to be individually rational. It contains the core and the prekernel, so it is never empty.

    Parameters
    ----------
    game
        TU game.
    tol
        Tolerance used in the comparisons.
    n_max
        Largest number of players accepted. The time grows exponentially with it.

    Notes
    -----
    The test is exact, up to `tol`. Write $y_i = x_i + d_i$. Coalition $Q$ can answer if and only if
    its excess is larger than $d(P \\cap Q)$, so $P$ has an objection without an answer if and only if
    some $d \\ge 0$ satisfies

    $$
    d(P) = e(P, x), \\qquad d(P \\cap Q) \\ge e(Q, x) \\text{ for all } Q,
    $$

    which is a linear program for each $P$. Coalitions with 3 members or more may need an LP backend
    (`pip install "tucoopy[lp]"`).

    References
    ----------
    Mas-Colell, A. (1989). An equivalence theorem for a bargaining set. *Journal of Mathematical
    Economics*, 18(2), 129-139.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={3: 60, 5: 60, 6: 60, 7: 60})
    >>> result = MasColellBargainingSet(g).check([0.0, 20.0, 40.0])
    >>> result.in_set, result.witness.coalition, result.witness.y
    (False, 3, [30.0, 30.0, 0.0])
    """

    game: GameProtocol
    tol: float = DEFAULT_BARGAINING_TOL
    n_max: int = 8

    def check(self, x: Sequence[float]) -> MasColellCheckResult:
        """
        Look for an objection that no coalition can answer.

        Parameters
        ----------
        x
            Allocation.

        Returns
        -------
        MasColellCheckResult
            Whether the allocation is in the set and, if it is not, the objection found.
        """
        n = self.game.n_players
        check_max_players(n, self.n_max, context="MasColellBargainingSet", parameter="n_max")
        x = [float(v) for v in x]
        if not PreImputationSet(self.game).contains(x, tol=self.tol):
            return MasColellCheckResult(in_set=False)

        tol = game_margin(self.game, self.tol)
        e = excesses(self.game, x)
        N = self.game.grand_coalition
        # Coalitions with the largest excess are the hardest to answer, so they come first.
        for P in sorted((P for P in range(1, N) if e[P] > tol), key=lambda P: -e[P]):
            d = self._unanswered_gains(P, e, tol)
            if d is not None:
                y = [x[i] + d[i] if i in d else 0.0 for i in range(n)]
                return MasColellCheckResult(in_set=False, witness=CoalitionObjection(P, y))
        return MasColellCheckResult(in_set=True)

    def contains(self, x: Sequence[float]) -> bool:
        """Return True if every objection to `x` has a counterobjection."""
        return self.check(x).in_set

    def _unanswered_gains(self, P: Coalition, e: Sequence[float], tol: float) -> dict[int, float] | None:
        """Gains $d$ of the members of $P$ in an objection without an answer, or None."""
        need: dict[Coalition, float] = {}
        for Q, excess in enumerate(e):
            shared = P & Q
            # Without members in common, or with all of P, the answer does not depend on d.
            if shared == 0:
                if excess > tol:
                    return None
            elif shared == P:
                if excess > e[P] + tol:
                    return None
            else:
                need[shared] = max(need.get(shared, 0.0), excess)

        members = players(P, n_players=self.game.n_players)
        d = cheapest_gains(members, need, context="MasColellBargainingSet")
        spare = e[P] - sum(d.values())
        if spare < -tol:
            return None
        return {i: gain + max(spare, 0.0) / len(members) for i, gain in d.items()}


__all__ = ["CoalitionObjection", "MasColellBargainingSet", "MasColellCheckResult"]
