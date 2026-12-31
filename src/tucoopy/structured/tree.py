"""
# Tree game, from the network.

A source supplies the players through a network with the shape of a tree, such as water pipes, gas pipelines
or power lines. Each node $k$ is linked to the previous one, on the way to the source, by a section that costs
$c_k$. A coalition pays for the sections that its members need to reach the source.

If the tree is a single line, this is the [airport game][tucoopy.structured.airport]: each section of the runway
is a section of the network.

The network is described by two lists. `parents[k]` is the node before $k$, or `None` if $k$ is linked straight
to the source, and `costs[k]` is the cost of the section between them. In general, player `i` is at node `i`.
If there are nodes without players, or with more than one, `locations[i]` says where player `i` is.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Generic

from ..base.exceptions import InvalidParameterError
from ..base.game import ValueFunctionGame
from ._utils import Number, check_amounts


@dataclass(frozen=True)
class _Tree(Generic[Number]):
    """A network after validation, without the sections that no player uses."""

    costs: list[Number]
    players: list[list[int]]
    children: list[list[int]]
    #: Nodes linked straight to the source.
    tops: list[int]
    n_players: int

    def walk(self, starts: Sequence[int]) -> Iterator[int]:
        """Go through the nodes from `starts` on. Each node comes before the ones that depend on it."""
        pending = list(starts)
        while pending:
            k = pending.pop()
            yield k
            pending += self.children[k]


def _read_tree(
    parents: Sequence[int | None], costs: Sequence[Number], locations: Sequence[int] | None
) -> _Tree[Number]:
    c = check_amounts(costs, name="costs")
    n_nodes = len(c)
    if len(parents) != n_nodes:
        raise InvalidParameterError(f"parents must have length {n_nodes}, like costs")
    if locations is None:
        locations = range(n_nodes)
    if len(locations) == 0:
        raise InvalidParameterError("locations must have at least one entry")
    mentioned = list(locations) + [p for p in parents if p is not None]
    if any(not 0 <= k < n_nodes for k in mentioned):
        raise InvalidParameterError(f"parents and locations must be between 0 and {n_nodes - 1}")

    players: list[list[int]] = [[] for _ in c]
    for i, k in enumerate(locations):
        players[k].append(i)
    children: list[list[int]] = [[] for _ in c]
    for k, p in enumerate(parents):
        if p is not None:
            children[p].append(k)

    tops = [k for k, p in enumerate(parents) if p is None]
    tree = _Tree(c, players, children, tops, len(locations))
    order = list(tree.walk(tops))
    if len(order) != n_nodes:
        raise InvalidParameterError("parents must lead every node to the source, without cycles")
    # From the ends to the source, so that a node loses its unused children before it is looked at.
    for k in reversed(order):
        children[k] = [j for j in children[k] if players[j] or children[j]]
    tops[:] = [k for k in tops if players[k] or children[k]]
    return tree


def tree_shapley(
    parents: Sequence[int | None], costs: Sequence[Number], locations: Sequence[int] | None = None
) -> list[Number]:
    """
    Compute what each player pays under the **Shapley value** of a tree game.

    Each section is divided equally among the players who use it, that is, those who are after it (Megiddo, 1978).

    Parameters
    ----------
    parents
        Previous node of each node, on the way to the source. `None` for the nodes linked straight to the source.
    costs
        Cost of the section between each node and the previous one. With `Fraction` values, the result is exact.
    locations
        Node of each player. By default, there is one player at each node, with the same number.

    Returns
    -------
    list
        Payment of each player.

    Raises
    ------
    InvalidParameterError
        If the lists have different lengths, some cost is negative or not finite, or some node does not lead to the
        source.

    Notes
    -----
    The time is proportional to the size of the network.

    Examples
    --------
    A pipe that costs 6 reaches player 0. From there, one branch goes to player 1 and another to player 2:

    >>> from tucoopy.structured import tree_shapley
    >>> tree_shapley([None, 0, 0], [6, 4, 1])
    [2.0, 6.0, 3.0]
    """
    tree = _read_tree(parents, costs, locations)
    order = list(tree.walk(tree.tops))
    users = [len(at_node) for at_node in tree.players]
    for k in reversed(order):
        users[k] += sum(users[j] for j in tree.children[k])

    zero = tree.costs[0] * 0
    x = [zero] * tree.n_players
    paid = [zero] * len(tree.costs)  # by each user, from the source to the node
    for k in order:
        paid[k] += tree.costs[k] / users[k]
        for j in tree.children[k]:
            paid[j] = paid[k]
        for i in tree.players[k]:
            x[i] = paid[k]
    return x


def tree_nucleolus(
    parents: Sequence[int | None], costs: Sequence[Number], locations: Sequence[int] | None = None
) -> list[Number]:
    """
    Compute what each player pays under the **nucleolus** of a tree game.

    A group of players at the end of the network pays at least for its own sections. What it pays beyond that helps
    with the sections before them. The nucleolus makes the smallest of these contributions as large as possible, where
    a single player counts as a contributor to the section that reaches them.

    Start at a node linked to the source, and consider the connected parts $Q$ of the network that contain it. The
    cost of $Q$ is covered by the players in it and by the branches that leave it. If they are $m(Q)$ in total and
    each contributes the same, the contribution is $c(Q) / m(Q)$. The part with the smallest contribution
    $\\lambda$ is settled: its players pay $\\lambda$, and each branch that leaves it delivers $\\lambda$. This
    amount is added to the cost of the first section of the branch, which is then solved in the same way.

    Parameters
    ----------
    parents
        Previous node of each node, on the way to the source. `None` for the nodes linked straight to the source.
    costs
        Cost of the section between each node and the previous one. With `Fraction` values, the result is exact.
    locations
        Node of each player. By default, there is one player at each node, with the same number.

    Returns
    -------
    list
        Payment of each player.

    Raises
    ------
    InvalidParameterError
        If the lists have different lengths, some cost is negative or not finite, or some node does not lead to the
        source.

    Notes
    -----
    No linear program and no coalitions. Megiddo (1978) gave the first algorithm of this kind, and Maschler, Potters
    and Reijnierse (2010) study the nucleolus of these games in detail.

    Examples
    --------
    >>> from tucoopy.structured import tree_nucleolus
    >>> tree_nucleolus([None, 0, 0], [6, 4, 1])
    [2.0, 6.0, 3.0]

    In a line, the result is the one of the airport game:

    >>> tree_nucleolus([None, 0, 1], [3, 2, 2])
    [1.5, 1.75, 3.75]
    """
    tree = _read_tree(parents, costs, locations)
    zero = tree.costs[0] * 0
    x = [zero] * tree.n_players
    pending = [(top, zero) for top in tree.tops]
    while pending:
        top, delivered = pending.pop()
        share, part = _smallest_share(tree, top, delivered)
        for k in part:
            for i in tree.players[k]:
                x[i] = share
            pending += [(j, share) for j in tree.children[k] if j not in part]
    return x


def _smallest_share(tree: _Tree[Number], top: int, delivered: Number) -> tuple[Number, set[int]]:
    """
    Find the connected part of the network, starting at `top`, with the smallest cost per contributor.

    `delivered` is the amount that must go through `top` to the section before it.

    Trying all parts would take too long. Dinkelbach's method starts from any part and asks if another one costs less
    than its contributors would give at the current share. For a fixed share, each branch answers by itself, so one
    pass from the ends to `top` is enough. The share decreases each time, and a few passes reach the smallest.
    """
    branch = list(tree.walk([top]))
    part = {top}
    share = (tree.costs[top] + delivered) / (len(tree.players[top]) + len(tree.children[top]))
    while True:
        # balance[k]: cost minus contributions if the part grows into k, in the best case. Below zero, it is worth it.
        balance: dict[int, Number] = {}
        for k in reversed(branch):
            # The branch that starts at k was a contributor, and is replaced by those at k.
            contributors = len(tree.players[k]) + len(tree.children[k]) - 1
            grown = [balance[j] for j in tree.children[k] if balance[j] < 0]
            balance[k] = sum(grown, tree.costs[k] - share * contributors)

        candidate: set[int] = set()
        cost, contributors = delivered, 1
        pending = [top]
        while pending:
            k = pending.pop()
            candidate.add(k)
            cost += tree.costs[k]
            contributors += len(tree.players[k]) + len(tree.children[k]) - 1
            pending += [j for j in tree.children[k] if balance[j] < 0]
        if cost / contributors >= share:
            return share, part
        share, part = cost / contributors, candidate


def tree_game(
    parents: Sequence[int | None], costs: Sequence[float], locations: Sequence[int] | None = None
) -> ValueFunctionGame:
    """
    Build the tree game, in which the value of a coalition is minus the cost of the sections it needs.

    The values are computed when they are needed, so building the game is fast. The other functions of the library
    accept it, but most of them go through all coalitions.

    Parameters
    ----------
    parents
        Previous node of each node, on the way to the source. `None` for the nodes linked straight to the source.
    costs
        Cost of the section between each node and the previous one.
    locations
        Node of each player. By default, there is one player at each node, with the same number.

    Returns
    -------
    ValueFunctionGame
        TU game with $v(S) = -c(S)$.

    Raises
    ------
    InvalidParameterError
        If the lists have different lengths, some cost is negative or not finite, or some node does not lead to the
        source.

    Examples
    --------
    >>> from tucoopy.structured import tree_game
    >>> g = tree_game([None, 0, 0], [6, 4, 1])
    >>> g.value(0b001), g.value(0b010), g.value(0b110)
    (-6.0, -10.0, -11.0)
    """
    tree = _read_tree(parents, costs, locations)
    users = [sum(1 << i for i in at_node) for at_node in tree.players]
    for k in reversed(list(tree.walk(tree.tops))):
        for j in tree.children[k]:
            users[k] |= users[j]
    sections = list(zip(users, tree.costs, strict=True))

    def value(S: int) -> float:
        return -sum((cost for mask, cost in sections if mask & S), 0.0)

    return ValueFunctionGame(n_players=tree.n_players, value_fn=value)


__all__ = ["tree_game", "tree_nucleolus", "tree_shapley"]
