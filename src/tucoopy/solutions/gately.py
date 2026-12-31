"""
# Gately point.

The Gately point is an imputation based on a proportionality condition involving individual rationality
and utopia payoffs.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..base.tolerance import game_margin
from ..base.types import GameProtocol
from ..base.exceptions import InvalidGameError, InvalidParameterError
from .tau import utopia_payoff


@dataclass(frozen=True)
class GatelyResult:
    """
    Result of the Gately point computation.

    Attributes
    ----------
    x
        Allocation vector (length `n_players`).
    d
        Common propensity-to-disrupt value.
    """

    x: list[float]
    d: float


def gately_point(game: GameProtocol, *, tol: float = 1e-12) -> GatelyResult:
    """
    Compute the **Gately point** for an essential TU cooperative game.

    The Gately point is a single-valued imputation obtained by equalizing
    the **propensity to disrupt** across players. For an imputation $x$,
    the propensity to disrupt of player $i$ is defined as:

    $$
    d_i(x) =
    \\frac{x(N \\setminus i) - v(N \\setminus i)}{x_i - v(\\{i\\})},
    $$

    i.e. what the others lose if $i$ leaves, relative to what $i$ loses.

    The Gately point is the imputation $x$ for which all players have the
    same propensity:

    $$
    d_1(x) = d_2(x) = \\cdots = d_n(x).
    $$

    For essential games (where $v(N) > \\sum_i v(\\{i\\})$), this condition
    yields a closed-form solution.

    Parameters
    ----------
    game : GameProtocol
        TU cooperative game.
    tol : float, default=1e-12
        Numerical tolerance for detecting non-essential games.

    Returns
    -------
    GatelyResult
        Allocation and common propensity-to-disrupt value.

    Raises
    ------
    InvalidParameterError
        If:
        - `n_players < 2`, or
    InvalidGameError
        If:
        - the game is non-essential, i.e.
          $v(N) \\le \\sum_i v(\\{i\\})$, or
        - $\\sum_i M_i \\le \\sum_i v(\\{i\\})$, where
          $M_i = v(N) - v(N \\setminus i)$, so no common propensity exists.

    Notes
    -----
    - Closed form: $x_i = v(i) + \\alpha (M_i - v(i))$ with
      $\\alpha = (v(N) - \\sum_j v(j)) / (\\sum_j M_j - \\sum_j v(j))$.
    - It lies in the imputation set whenever $M_i \\ge v(\\{i\\})$ for every player
      (e.g. in superadditive games).
    - It balances the incentives of players to leave the grand coalition.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.solutions import gately_point
    >>> [round(v, 4) for v in gately_point(g).x]
    [53.3333, 40.0, 26.6667]
    """
    n = game.n_players
    if n < 2:
        raise InvalidParameterError("gately_point requires n_players >= 2")

    vN = float(game.value(game.grand_coalition))
    v1 = [float(game.value(1 << i)) for i in range(n)]
    M = utopia_payoff(game)

    tol = game_margin(game, tol)
    surplus = vN - float(sum(v1))
    if surplus <= tol:
        raise InvalidGameError("gately_point undefined for non-essential games (need v(N) > sum v({i}))")
    spread = float(sum(M)) - float(sum(v1))
    if spread <= tol:
        raise InvalidGameError("gately_point undefined: need sum_i (v(N) - v(N minus i)) > sum_i v({i})")

    # Equal propensities d mean x_i - v(i) = (M_i - v(i)) / (1 + d); efficiency fixes the factor.
    alpha = surplus / spread
    x = [v1[i] + alpha * (M[i] - v1[i]) for i in range(n)]
    return GatelyResult(x=x, d=float(1.0 / alpha - 1.0))


__all__ = ["GatelyResult", "gately_point"]
