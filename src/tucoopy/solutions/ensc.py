"""
# ENSC value (Equal Non-Separable Contribution).
"""

from __future__ import annotations

from ..base.types import GameProtocol


def ensc_value(game: GameProtocol) -> list[float]:
    """
    Compute the **ENSC value** (Equal Non-Separable Contribution).

    Each player receives the marginal contribution to the grand coalition, and what
    is missing (or left over) to reach $v(N)$ is split equally:

    $$
    x_i = M_i + \\frac{v(N) - \\sum_j M_j}{n},
    \\qquad M_i = v(N) - v(N \\setminus \\{i\\}).
    $$

    Parameters
    ----------
    game : GameProtocol
        TU game.

    Returns
    -------
    list[float]
        ENSC allocation vector.

    Notes
    -----
    - $M_i$ is the *separable contribution* of player $i$, and the amount split equally
      is the *non-separable contribution*.
    - The ENSC value of a game is the CIS value of its dual game.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> ensc_value(g)
    [60.0, 40.0, 20.0]
    """
    n = game.n_players
    N = game.grand_coalition
    vN = float(game.value(N))
    separable = [vN - float(game.value(N & ~(1 << i))) for i in range(n)]
    share = (vN - sum(separable)) / float(n)
    return [m + share for m in separable]


__all__ = ["ensc_value"]
