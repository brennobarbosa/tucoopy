"""
# Exact nucleolus.

The nucleolus and the pre-nucleolus in fractions, without rounding errors and without an
LP backend. Use them when the answer must be exact, or to check a result in floating point.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..base._checks import check_max_players
from ..base.exceptions import InvalidGameError
from ..base.types import GameProtocol
from ._exact_lp import Span, minimize_largest


@dataclass(frozen=True)
class ExactNucleolusResult:
    """
    Nucleolus or pre-nucleolus in fractions.

    Attributes
    ----------
    x
        Allocation.
    levels
        Largest excess left by each round, in decreasing order.
    """

    x: list[Fraction]
    levels: list[Fraction]


def to_fraction(value: float | Fraction) -> Fraction:
    """
    Fraction with the value of a number, as it is written.

    A `float` is read as the decimal number that Python shows: `0.1` is 1/10, and not the
    binary number closest to it.

    Examples
    --------
    >>> to_fraction(0.1)
    Fraction(1, 10)
    """
    if isinstance(value, float):
        return Fraction(repr(float(value)))
    return Fraction(value)


def _solve(game: GameProtocol, *, individual: bool, max_players: int, context: str) -> ExactNucleolusResult:
    n = game.n_players
    check_max_players(n, max_players, context=context)
    N = game.grand_coalition
    values = {S: to_fraction(game.value(S)) for S in range(1, N + 1)}
    lower = {i: values[1 << i] for i in range(n)} if individual else {}
    if individual and sum(lower.values()) > values[N]:
        raise InvalidGameError(f"{context} undefined: imputation set is empty (sum v({{i}}) > v(N))")

    span = Span(n)
    settled = {N: values[N]}
    levels: list[Fraction] = []
    open_coalitions = span.outside(range(1, N))
    x = [values[N]]
    while open_coalitions:
        res = minimize_largest(
            n, open_values={S: values[S] for S in open_coalitions}, settled=settled, lower=lower
        )
        assert res is not None  # the imputation set is not empty
        x = res.x
        levels.append(res.t)
        for S in res.coalitions:
            if span.add(S):
                settled[S] = values[S] - res.t
        for i in res.bounds:
            if span.add(1 << i):
                settled[1 << i] = lower[i]
        open_coalitions = span.outside(open_coalitions)
    return ExactNucleolusResult(x=x, levels=levels)


def exact_nucleolus(game: GameProtocol, *, max_players: int = 15) -> ExactNucleolusResult:
    """
    Compute the **nucleolus** in fractions.

    Parameters
    ----------
    game
        TU game. Values of type `float` are read as the decimal number that Python shows, so `0.1` is 1/10.
        For values such as 1/3, use a game object whose `value` method returns `Fraction`.
    max_players
        Largest number of players accepted. The time grows with the $2^n$ coalitions.

    Returns
    -------
    ExactNucleolusResult
        Allocation and levels, in fractions.

    Raises
    ------
    InvalidGameError
        If the imputation set is empty, i.e. $\\sum_i v(\\{i\\}) > v(N)$.

    Notes
    -----
    Does not need a solver. For games with more players, use
    [`nucleolus`][tucoopy.solutions.nucleolus.nucleolus].

    Examples
    --------
    An estate of 100 divided among three creditors:

    >>> from tucoopy.games import bankruptcy_game
    >>> from tucoopy.solutions import exact_nucleolus
    >>> [str(xi) for xi in exact_nucleolus(bankruptcy_game(100, [100, 200, 300])).x]
    ['100/3', '100/3', '100/3']
    """
    return _solve(game, individual=True, max_players=max_players, context="exact_nucleolus")


def exact_prenucleolus(game: GameProtocol, *, max_players: int = 15) -> ExactNucleolusResult:
    """
    Compute the **pre-nucleolus** in fractions.

    It is like [`exact_nucleolus`][tucoopy.solutions.exact.exact_nucleolus], but the players may receive less than
    they are worth alone.

    Parameters
    ----------
    game
        TU game.
    max_players
        Largest number of players accepted.

    Returns
    -------
    ExactNucleolusResult
        Allocation and levels, in fractions.

    Examples
    --------
    >>> from tucoopy import Game
    >>> from tucoopy.solutions import exact_prenucleolus
    >>> g = Game.from_coalitions(n_players=2, values={1: 2, 2: 1, 3: 2})
    >>> [str(xi) for xi in exact_prenucleolus(g).x]
    ['3/2', '1/2']
    """
    return _solve(game, individual=False, max_players=max_players, context="exact_prenucleolus")


__all__ = ["ExactNucleolusResult", "exact_nucleolus", "exact_prenucleolus", "to_fraction"]
