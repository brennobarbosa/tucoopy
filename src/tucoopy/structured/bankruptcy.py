"""
# Bankruptcy game, from the claims.

An estate $E$ is not enough to pay the claims $d_1, \\dots, d_n$. The game is the one built by
[`bankruptcy_game`][tucoopy.games.bankruptcy.bankruptcy_game].
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import comb

from ..base.exceptions import InvalidParameterError
from ._utils import Number, check_amounts


def _equal_awards(estate: Number, claims: list[Number]) -> list[Number]:
    """Everyone receives the same amount, up to their claim."""
    x = list(claims)
    left = estate
    for k, i in enumerate(sorted(range(len(claims)), key=lambda i: claims[i])):
        x[i] = min(claims[i], left / (len(claims) - k))
        left -= x[i]
    return x


def bankruptcy_nucleolus(estate: Number, claims: Sequence[Number]) -> list[Number]:
    """
    Compute the **nucleolus** of a bankruptcy game.

    It is the rule of the Talmud (Aumann and Maschler, 1985). If the estate is at most half of the total
    claims, everyone receives the same amount, up to half of their claim. Otherwise, everyone loses the same
    amount, up to half of their claim.

    Parameters
    ----------
    estate
        Amount to be divided, between zero and the sum of the claims.
    claims
        Claim of each player. If all values are `Fraction`, the result is exact.

    Returns
    -------
    list
        Amount that each player receives.

    Raises
    ------
    InvalidParameterError
        If some value is negative or not finite, or the estate is larger than the sum of the claims.

    Notes
    -----
    Takes $O(n \\log n)$ operations, and no linear program.

    Examples
    --------
    >>> from tucoopy.structured import bankruptcy_nucleolus
    >>> bankruptcy_nucleolus(200, [100, 200, 300])
    [50.0, 75.0, 75.0]
    """
    d = check_amounts(claims, name="claims")
    E = check_amounts([estate], name="estate")[0]
    total = sum(d, d[0] * 0)
    if E > total:
        raise InvalidParameterError("estate must be at most the sum of the claims")
    half = [di / 2 for di in d]
    if 2 * E <= total:
        return _equal_awards(E, half)
    return [di - loss for di, loss in zip(d, _equal_awards(total - E, half))]


def bankruptcy_shapley(estate: int, claims: Sequence[int]) -> list[float]:
    """
    Compute the **Shapley value** of a bankruptcy game with integer values.

    The players arrive in random order, and each one takes their claim, or what is left of the estate. The
    Shapley value is the average of what they receive (O'Neill, 1982).

    Parameters
    ----------
    estate
        Amount to be divided. It must be an integer.
    claims
        Claim of each player. They must be integers.

    Returns
    -------
    list[float]
        Amount that each player receives.

    Raises
    ------
    InvalidParameterError
        If some value is negative or not an integer, or the estate is larger than the sum of the claims.

    Notes
    -----
    Counts the groups with each size and each sum of claims, in $O(n^2 E)$ operations. The time depends on the
    estate: use a larger unit, such as thousands, when the values are large.

    Examples
    --------
    >>> from tucoopy.structured import bankruptcy_shapley
    >>> [round(xi, 4) for xi in bankruptcy_shapley(200, [100, 200, 300])]
    [33.3333, 83.3333, 83.3333]
    """
    check_amounts(claims, name="claims")
    check_amounts([estate], name="estate")
    if any(int(v) != v for v in (estate, *claims)):
        raise InvalidParameterError("bankruptcy_shapley requires integer values")
    E, d = int(estate), [int(di) for di in claims]
    if E > sum(d):
        raise InvalidParameterError("estate must be at most the sum of the claims")
    n = len(d)
    if E == 0:
        return [0.0] * n

    # counts[k][s]: number of groups with k players and claims that add up to s < E.
    counts = [[0] * E for _ in range(n + 1)]
    counts[0][0] = 1
    for di in d:
        for k in range(n, 0, -1):
            for s in range(E - 1, di - 1, -1):
                counts[k][s] += counts[k - 1][s - di]

    share: dict[int, float] = {}
    for di in set(d):
        total = Fraction(0)
        before = counts[0]  # groups without this player, one size at a time
        for k in range(n):
            if k:
                current = counts[k]
                before = [current[s] - (before[s - di] if s >= di else 0) for s in range(E)]
            taken = sum(q * min(di, E - s) for s, q in enumerate(before) if q)
            total += Fraction(taken, n * comb(n - 1, k))
        share[di] = float(total)
    return [share[di] for di in d]


__all__ = ["bankruptcy_nucleolus", "bankruptcy_shapley"]
