"""
# Proportional value.

The proportional solution allocates the grand coalition value proportionally to singleton worths.
"""

from __future__ import annotations

from ..base.exceptions import InvalidGameError
from ..base.types import GameProtocol


def proportional_value(game: GameProtocol) -> list[float]:
    """
    Compute the **proportional solution** for a TU game.

    The proportional solution distributes the grand coalition value
    proportionally to singleton values:

    $$
    x_i = \\frac{v(\\{i\\})}{\\sum_j v(\\{j\\})} \\, v(N).
    $$

    Parameters
    ----------
    game : GameProtocol
        TU game.

    Returns
    -------
    list[float]
        Proportional allocation vector.

    Raises
    ------
    InvalidGameError
        If the singleton values add up to zero and $v(N) \\ne 0$: there is no proportion
        to follow.

    Notes
    -----
    - If the singleton values add up to zero and $v(N) = 0$, returns the zero vector.
    - Used frequently in introductory examples and comparisons.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=2, values={1: 1, 2: 3, 3: 8})
    >>> proportional_value(g)
    [2.0, 6.0]
    """
    n = game.n_players
    vN = float(game.value(game.grand_coalition))
    singletons = [float(game.value(1 << i)) for i in range(n)]
    s = sum(singletons)
    if abs(s) <= 1e-12 * max(1.0, *(abs(v) for v in singletons)):
        if vN != 0.0:
            raise InvalidGameError(
                "proportional value is undefined: singleton values add up to 0 but v(N) != 0"
            )
        return [0.0 for _ in range(n)]
    return [v / s * vN for v in singletons]


__all__ = ["proportional_value"]
