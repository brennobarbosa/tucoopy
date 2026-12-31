"""
# Airport game, from the costs.

Player $i$ needs a runway that costs $c_i$, and a runway serves everyone who needs a shorter one, so a
coalition pays the largest cost among its members. The game is the one built by
[`airport_game`][tucoopy.games.airport.airport_game], but here the result is **what each player pays**, a
positive number.
"""

from __future__ import annotations

from collections.abc import Sequence

from ._utils import Number, check_amounts


def airport_shapley(costs: Sequence[Number]) -> list[Number]:
    """
    Compute what each player pays under the **Shapley value** of an airport game.

    Order the players by cost. The first section of the runway is used by all of them, the second by all
    but the first, and so on. Each section is divided equally among those who use it (Littlechild and
    Owen, 1973):

    $$
    \\phi_i = \\sum_{k=1}^{i} \\frac{c_k - c_{k-1}}{n - k + 1}, \\qquad c_0 = 0.
    $$

    Parameters
    ----------
    costs
        Cost of the runway that each player needs. With `Fraction` values, the result is exact.

    Returns
    -------
    list
        Payment of each player, in the order of `costs`.

    Raises
    ------
    InvalidParameterError
        If there are no costs, or some cost is negative or not finite.

    Notes
    -----
    Takes $O(n \\log n)$ operations.

    Examples
    --------
    >>> from tucoopy.structured import airport_shapley
    >>> airport_shapley([3, 5, 7])
    [1.0, 2.0, 4.0]
    """
    c = check_amounts(costs, name="costs")
    n = len(c)
    x = list(c)
    paid = previous = c[0] * 0
    for k, i in enumerate(sorted(range(n), key=lambda i: c[i])):
        paid += (c[i] - previous) / (n - k)
        previous = c[i]
        x[i] = paid
    return x


def airport_nucleolus(costs: Sequence[Number]) -> list[Number]:
    """
    Compute what each player pays under the **nucleolus** of an airport game.

    Order the players by cost. In each step, the players $1, \\dots, m$ who still have to pay would settle for

    $$
    \\lambda = \\min\\left\\{ \\frac{c_1}{2}, \\frac{c_2}{3}, \\dots, \\frac{c_{m-1}}{m}, \\frac{c_m}{m} \\right\\}.
    $$

    Everyone up to the last player who attains the minimum pays $\\lambda$. The amount collected is subtracted from the
    other costs, and the next step deals with the players who are left.

    Parameters
    ----------
    costs
        Cost of the runway that each player needs. With `Fraction` values, the result is exact.

    Returns
    -------
    list
        Payment of each player, in the order of `costs`.

    Raises
    ------
    InvalidParameterError
        If there are no costs, or some cost is negative or not finite.

    Notes
    -----
    Takes at most $O(n^2)$ operations, and no linear program. See Littlechild (1974).

    Examples
    --------
    >>> from tucoopy.structured import airport_nucleolus
    >>> airport_nucleolus([3, 5, 7])
    [1.5, 1.75, 3.75]
    """
    c = check_amounts(costs, name="costs")
    order = sorted(range(len(c)), key=lambda i: c[i])
    x = list(c)
    paid = c[0] * 0
    while order:
        m = len(order)
        shares = [(c[i] - paid) / (k + 2 if k < m - 1 else m) for k, i in enumerate(order)]
        share = min(shares)
        last = max(k for k, s in enumerate(shares) if s == share)
        for i in order[: last + 1]:
            x[i] = share
        paid += share * (last + 1)
        order = order[last + 1 :]
    return x


__all__ = ["airport_shapley", "airport_nucleolus"]
