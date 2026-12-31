"""
# ESD value (Equal Surplus Division).
"""

from __future__ import annotations

from ..base.types import GameProtocol


def esd_value(game: GameProtocol) -> list[float]:
    """
    Compute the **Equal Surplus Division (ESD)** value.

    The ESD value distributes the surplus equally on top of singleton values:

    $$
    x_i = v(\\{i\\}) + \\frac{v(N) - \\sum_j v(\\{j\\})}{n}.
    $$

    Parameters
    ----------
    game : GameProtocol
        TU game.

    Returns
    -------
    list[float]
        ESD allocation vector.

    Notes
    -----
    - It is the same allocation as the CIS value. Both names are used in the literature,
      so the library has a function for each.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=2, values={1: 1, 2: 3, 3: 8})
    >>> from tucoopy.solutions import esd_value
    >>> esd_value(g)
    [3.0, 5.0]
    """
    n = game.n_players
    vN = float(game.value(game.grand_coalition))
    v1 = [float(game.value(1 << i)) for i in range(n)]
    surplus = (vN - sum(v1)) / float(n)
    return [v + surplus for v in v1]


__all__ = ["esd_value"]
