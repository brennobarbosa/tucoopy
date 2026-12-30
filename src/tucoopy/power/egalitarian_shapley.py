"""
# Egalitarian Shapley value.

Convex combination of the Shapley value and the equal division of $v(N)$.
"""

from __future__ import annotations

from ..base.exceptions import InvalidParameterError
from ..base.types import GameProtocol
from ..solutions.egalitarian import egalitarian_value
from ..solutions.shapley import shapley_value


def egalitarian_shapley_value(game: GameProtocol, *, alpha: float = 0.5) -> list[float]:
    """
    Egalitarian Shapley value.

    $$\\phi^{\\alpha}_i = \\alpha \\, Sh_i + (1 - \\alpha) \\frac{v(N)}{n}.$$

    Parameters
    ----------
    game : GameProtocol
        TU game.
    alpha : float, default=0.5
        Weight of the Shapley value, in [0, 1]. `alpha=1` is the Shapley value
        and `alpha=0` the equal division.

    Returns
    -------
    list[float]
        Egalitarian Shapley allocation (efficient: it sums to $v(N)$).

    References
    ----------
    Joosten, R. (1996). Dynamics, equilibria and values. PhD thesis,
    Maastricht University.
    """
    a = float(alpha)
    if not 0.0 <= a <= 1.0:
        raise InvalidParameterError("alpha must be in [0,1]")
    return [a * s + (1.0 - a) * e for s, e in zip(shapley_value(game), egalitarian_value(game))]


__all__ = ["egalitarian_shapley_value"]
