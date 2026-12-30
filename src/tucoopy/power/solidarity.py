"""
# Solidarity value.

Nowak and Radzik's (1994) solidarity value: like the Shapley value, but players
receive the *average* marginal contribution of the coalition they join.
"""

from __future__ import annotations

from math import factorial

from ..base.types import GameProtocol


def solidarity_value(game: GameProtocol) -> list[float]:
    """
    Solidarity value for a TU game.

    $$\\psi_i = \\sum_{S \\ni i} \\frac{(n-|S|)!\\,(|S|-1)!}{n!} A(S), \\qquad
    A(S) = \\frac{1}{|S|} \\sum_{j \\in S} \\left[v(S) - v(S \\setminus j)\\right].$$

    Parameters
    ----------
    game : GameProtocol
        TU game.

    Returns
    -------
    list[float]
        Solidarity value allocation (efficient: it sums to $v(N)$).

    Notes
    -----
    - Averaging inside each coalition lets weaker players (even null players)
      benefit from the contributions of stronger ones.

    References
    ----------
    Nowak, A. S., & Radzik, T. (1994). A solidarity value for n-person
    transferable utility games. International Journal of Game Theory, 23, 43-48.
    """
    n = game.n_players
    n_fact = factorial(n)
    out = [0.0] * n

    for S in range(1, 1 << n):
        members = [i for i in range(n) if S & (1 << i)]
        s = len(members)
        vS = float(game.value(S))
        avg = sum(vS - float(game.value(S & ~(1 << j))) for j in members) / float(s)
        share = factorial(n - s) * factorial(s - 1) / n_fact * avg
        for i in members:
            out[i] += share

    return out


__all__ = ["solidarity_value"]
