"""
# Numerical tolerances.

Every comparison in the library uses a tolerance `tol`, in the same unit as the values
of the game. Sums of large numbers carry a larger rounding error, so a small margin
proportional to the size of the values is added to it:

$$
\\text{margin} = \\text{tol} + 10^{-11} \\cdot \\text{scale}.
$$

With `tol=0` there is no margin, and the comparison is exact.

Examples
--------
>>> from tucoopy.base.tolerance import margin
>>> margin(0.01, 120.0) < 0.0100001
True
>>> margin(0.0, 1e9)
0.0
"""

from __future__ import annotations

from .types import GameProtocol

RELATIVE_TOL: float = 1e-11


def margin(tol: float, scale: float) -> float:
    """
    Tolerance for comparing numbers whose size is about `scale`.

    Parameters
    ----------
    tol
        Absolute tolerance. If it is zero, the comparison is exact.
    scale
        Largest absolute value involved in the comparison.

    Returns
    -------
    float
        `tol` plus the margin for rounding errors.
    """
    t = float(tol)
    return t + RELATIVE_TOL * abs(float(scale)) if t > 0.0 else t


def game_margin(game: GameProtocol, tol: float) -> float:
    """
    Tolerance for comparing payoffs and excesses of a game.

    The size of the game is the largest absolute value among $v(N)$, $v(\\{i\\})$ and
    $v(N \\setminus \\{i\\})$, which can be found without listing all coalitions.

    Parameters
    ----------
    game
        TU game.
    tol
        Absolute tolerance. If it is zero, the comparison is exact.

    Returns
    -------
    float
        `tol` plus the margin for rounding errors.
    """
    N = game.grand_coalition
    size = abs(float(game.value(N)))
    for i in range(game.n_players):
        size = max(size, abs(float(game.value(1 << i))), abs(float(game.value(N & ~(1 << i)))))
    return margin(tol, size)


__all__ = ["RELATIVE_TOL", "margin", "game_margin"]
