"""Calculations shared by the bargaining sets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..backends.lp import linprog_solve
from ..base.coalition import Coalition
from ..base.types import GameProtocol


def excesses(game: GameProtocol, x: Sequence[float]) -> list[float]:
    """Excess $v(S) - x(S)$ of every coalition, in the order of the masks."""
    paid = [0.0]
    for xi in x:
        paid += [p + xi for p in paid]
    return [float(game.value(S)) - p for S, p in enumerate(paid)]


def cheapest_gains(
    members: Sequence[int], need: Mapping[Coalition, float], *, context: str
) -> dict[int, float]:
    """
    Smallest total of gains $d \\ge 0$ such that $d(R)$ is at least `need[R]`, for each group $R$.

    Parameters
    ----------
    members
        Players that can gain.
    need
        Lower bound of the total gain of each group of members. Groups left out have no bound.
    context
        Name used in the error messages of the solver.

    Returns
    -------
    dict[int, float]
        Gain of each member.
    """
    d = {k: max(0.0, need.get(1 << k, 0.0)) for k in members}
    if all(sum(d[k] for k in members if R >> k & 1) >= bound for R, bound in need.items()):
        return d
    if len(members) == 2:
        i, j = members
        d[i] = need[1 << i | 1 << j] - d[j]
        return d
    groups = [R for R, bound in need.items() if bound > 0.0]
    res = linprog_solve(
        [1.0] * len(members),
        A_ub=[[-1.0 if R >> k & 1 else 0.0 for k in members] for R in groups],
        b_ub=[-need[R] for R in groups],
        bounds=[(0.0, None)] * len(members),
        context=context,
    )
    return dict(zip(members, map(float, res.x.tolist())))
