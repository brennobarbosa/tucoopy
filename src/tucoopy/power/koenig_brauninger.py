"""
# Koenig–Bräuninger power index.

Also known as the inclusiveness index: the share of winning coalitions that
contain a given player.
"""

from __future__ import annotations

from ..base.types import GameProtocol
from ._simple_utils import require_complete_simple_game


def koenig_brauninger_index(game: GameProtocol) -> list[float]:
    """
    Koenig-Bräuninger (inclusiveness) index for a simple game.

    $$KB_i = \\frac{|\\{S \\text{ winning} : i \\in S\\}|}{|\\{S \\text{ winning}\\}|}.$$

    Parameters
    ----------
    game : Game
        Complete simple game.

    Returns
    -------
    list[float]
        Koenig-Bräuninger index, each entry in $[0, 1]$ (zeros if no coalition wins).

    Notes
    -----
    - The entries do **not** sum to 1 in general.
    - A veto player has index 1; in a monotone game a null player has index 1/2.

    References
    ----------
    König, T., & Bräuninger, T. (1998). The inclusiveness of European decision
    rules. Journal of Theoretical Politics, 10(1), 125-142.
    """
    require_complete_simple_game(game)
    n = game.n_players
    winning = [S for S in range(1 << n) if float(game.value(S)) == 1.0]
    if not winning:
        return [0.0] * n
    return [sum(1 for S in winning if S & (1 << i)) / float(len(winning)) for i in range(n)]


__all__ = ["koenig_brauninger_index"]
