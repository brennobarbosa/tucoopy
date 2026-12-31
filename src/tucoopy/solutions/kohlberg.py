"""
# Kohlberg's criterion.

Checks whether an allocation is the nucleolus or the pre-nucleolus without computing it, and
shows how to improve the allocation when it is not.

Definition
----------
Let $\\mathcal{D}(\\alpha, x)$ be the set of proper coalitions with excess at least $\\alpha$. An efficient
allocation $x$ is the pre-nucleolus if, and only if, every nonempty $\\mathcal{D}(\\alpha, x)$ is balanced: there
are weights $\\lambda_S > 0$ with

$$
\\sum_{S \\in \\mathcal{D}(\\alpha, x)} \\lambda_S \\mathbf{1}_S = \\mathbf{1}_N.
$$

For the nucleolus, the players who receive exactly $v(\\{i\\})$ may also enter the sum, with weights
$\\mu_i \\ge 0$.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..base._checks import check_length
from ..base.coalition import players
from ..base.exceptions import InvalidParameterError
from ..base.tolerance import game_margin
from ..base.types import GameProtocol
from ._exact_lp import Span, minimize_largest
from .exact import to_fraction
from .nucleolus import _affine_excesses


@dataclass(frozen=True)
class NucleolusCheck:
    """
    Result of the verification.

    Attributes
    ----------
    valid
        Whether the allocation is the nucleolus (or the pre-nucleolus).
    reason
        Explanation of the result.
    level
        If a collection is not balanced, the smallest excess in it.
    coalitions
        Coalitions whose excess can be reduced, as bitmasks.
    direction
        Change in the payoffs that reduces the excess of all these `coalitions`, at no cost to the
        coalitions with larger excess. It adds up to zero, and its largest entry is 1 in absolute value.
    """

    valid: bool
    reason: str
    level: float | None = None
    coalitions: list[int] | None = None
    direction: list[float] | None = None

    def __bool__(self) -> bool:
        return self.valid


def _verify(
    game: GameProtocol,
    x: Sequence[float | Fraction],
    *,
    individual: bool,
    tol: float,
    excess: Callable[[int, float, GameProtocol], float] | None,
) -> NucleolusCheck:
    n = game.n_players
    check_length(x, n)
    if tol < 0:
        raise InvalidParameterError("tol must be nonnegative")
    N = game.grand_coalition
    margin = Fraction(game_margin(game, tol))
    xs = [to_fraction(xi) for xi in x]
    name = "nucleolus" if individual else "pre-nucleolus"

    total = to_fraction(game.value(N))
    if abs(sum(xs) - total) > margin:
        return NucleolusCheck(False, f"not efficient: the payoffs add up to {float(sum(xs)):g}, and v(N) = {float(total):g}")
    slack = [xi - to_fraction(game.value(1 << i)) for i, xi in enumerate(xs)]
    if individual:
        worse = next((i for i, s in enumerate(slack) if s < -margin), None)
        if worse is not None:
            return NucleolusCheck(False, f"not individually rational: player {worse} receives less than v({{{worse}}})")
    held = {i: Fraction(0) for i, s in enumerate(slack) if s <= margin} if individual else {}

    excesses: list[tuple[Any, int]]
    if excess is None:
        excesses = [
            (to_fraction(game.value(S)) - sum((xs[i] for i in players(S, n_players=n)), Fraction(0)), S)
            for S in range(1, N)
        ]
    else:
        affine = _affine_excesses(game, excess)
        if any(sum(e.coeffs) <= 0 for e in affine):
            raise InvalidParameterError("excess must decrease when x(S) increases")
        excesses = [(Fraction(e.const) - sum(Fraction(c) * xi for c, xi in zip(e.coeffs, xs)), e.label) for e in affine]
    excesses.sort(key=lambda pair: (-pair[0], pair[1]))

    span = Span(n)
    settled = {N: Fraction(0)}
    k = 0
    while k < len(excesses) and len(span) < n:
        # Next collection: the coalitions tied with the largest excess not yet considered.
        level = excesses[k][0]
        group = []
        while k < len(excesses) and excesses[k][0] >= level - margin:
            group.append(excesses[k][1])
            level_end = excesses[k][0]
            k += 1
        pending = span.outside(group)
        while pending:
            # Is there a transfer that helps every pending coalition and does not touch the settled ones?
            outside = span.outside(range(1, N))
            wanted = set(pending)
            res = minimize_largest(
                n,
                open_values={S: Fraction(0 if S in wanted else -1) for S in outside},
                settled=settled,
                lower=held,
            )
            assert res is not None  # x = 0 satisfies the conditions
            if res.t < 0:
                largest = max(abs(d) for d in res.x)
                return NucleolusCheck(
                    False,
                    f"not the {name}: the excess of {len(pending)} coalition(s) can be reduced "
                    "without increasing any larger excess",
                    level=float(level_end),
                    coalitions=sorted(pending),
                    direction=[float(d / largest) for d in res.x],
                )
            for S in res.coalitions + [1 << i for i in res.bounds]:
                if span.add(S):
                    settled[S] = Fraction(0)
            pending = span.outside(pending)
    if len(span) < n:
        return NucleolusCheck(False, "the excesses do not determine a single allocation")
    return NucleolusCheck(True, f"it is the {name}: every collection of the criterion is balanced")


def verify_nucleolus(
    game: GameProtocol,
    x: Sequence[float | Fraction],
    *,
    tol: float = 1e-7,
    excess: Callable[[int, float, GameProtocol], float] | None = None,
) -> NucleolusCheck:
    """
    Check whether an allocation is the **nucleolus**, by Kohlberg's criterion.

    The check does not depend on how `x` was found, so it can confirm results of this library, of
    another program, or worked out by hand.

    Parameters
    ----------
    game
        TU game.
    x
        Allocation, in `float` or `Fraction`.
    tol
        Excesses that differ by less than `tol` are considered equal. With `tol=0` and an allocation in
        fractions, the answer is a proof: no step has rounding errors.
    excess
        Another excess function, as in [`nucleolus`][tucoopy.solutions.nucleolus.nucleolus].

    Returns
    -------
    NucleolusCheck
        True or false in a condition, with the reason and, if it is false, a way to improve the allocation.

    Examples
    --------
    >>> from tucoopy import Game
    >>> from tucoopy.solutions import verify_nucleolus
    >>> g = Game.from_coalitions(n_players=3, values={3: 60, 5: 40, 6: 20, 7: 100})
    >>> verify_nucleolus(g, [50, 30, 20]).valid
    True

    In another split, players 0 and 1 can be helped by a transfer from player 2:

    >>> check = verify_nucleolus(g, [40, 30, 30])
    >>> check.valid, check.coalitions, check.direction[2]
    (False, [3], -1.0)
    """
    return _verify(game, x, individual=True, tol=tol, excess=excess)


def verify_prenucleolus(
    game: GameProtocol,
    x: Sequence[float | Fraction],
    *,
    tol: float = 1e-7,
    excess: Callable[[int, float, GameProtocol], float] | None = None,
) -> NucleolusCheck:
    """
    Check whether an allocation is the **pre-nucleolus**, by Kohlberg's criterion.

    It is like [`verify_nucleolus`][tucoopy.solutions.kohlberg.verify_nucleolus], but the players may receive less
    than they are worth alone.

    Parameters
    ----------
    game
        TU game.
    x
        Allocation, in `float` or `Fraction`.
    tol
        Excesses that differ by less than `tol` are considered equal.
    excess
        Another excess function, as in [`prenucleolus`][tucoopy.solutions.nucleolus.prenucleolus].

    Returns
    -------
    NucleolusCheck
        True or false in a condition, with the reason and, if it is false, a way to improve the allocation.

    Examples
    --------
    >>> from tucoopy import Game
    >>> from tucoopy.solutions import verify_prenucleolus
    >>> g = Game.from_coalitions(n_players=2, values={1: 2, 2: 1, 3: 2})
    >>> bool(verify_prenucleolus(g, [1.5, 0.5]))
    True
    """
    return _verify(game, x, individual=False, tol=tol, excess=excess)


__all__ = ["NucleolusCheck", "verify_nucleolus", "verify_prenucleolus"]
