"""
# Games written as rules.

Many games are a sum of simple rules: a link that is worth 5 if both ends take part, a fee that is paid
if a certain player is not there. Each rule says who must be in the coalition, who must be out, and how
much it adds:

$$
v(S) = \\sum_{k \\,:\\, P_k \\subseteq S,\\; N_k \\cap S = \\emptyset} w_k.
$$

The Shapley value is the sum of the values of the rules, so it depends on the number of rules, and not on
the number of coalitions (Ieong and Shoham, 2005).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import comb

from ..base.exceptions import InvalidParameterError
from ..base.game import ValueFunctionGame


@dataclass(frozen=True)
class Rule:
    """
    One rule: `value` is added when every player in `present` is in the coalition and nobody in `absent` is.

    Attributes
    ----------
    present
        Players who must be in the coalition. At least one, because the empty coalition is worth zero.
    value
        Amount that the rule adds. It may be negative.
    absent
        Players who must be out of the coalition.
    """

    present: Iterable[int]
    value: float
    absent: Iterable[int] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "present", frozenset(self.present))
        object.__setattr__(self, "absent", frozenset(self.absent))


def _groups(rules: Sequence[Rule], n_players: int) -> list[tuple[frozenset[int], frozenset[int], float]]:
    if n_players < 1:
        raise InvalidParameterError("n_players must be >= 1")
    out = []
    for k, rule in enumerate(rules):
        present, absent = frozenset(rule.present), frozenset(rule.absent)
        if not present:
            raise InvalidParameterError(f"rule {k}: at least one player must be present")
        if present & absent:
            raise InvalidParameterError(f"rule {k}: a player cannot be both present and absent")
        if any(not 0 <= i < n_players for i in present | absent):
            raise InvalidParameterError(f"rule {k}: players must be between 0 and {n_players - 1}")
        out.append((present, absent, float(rule.value)))
    return out


def rules_shapley(n_players: int, rules: Sequence[Rule]) -> list[float]:
    """
    Compute the **Shapley value** of a game written as rules.

    In a rule with $p$ players present, $q$ absent and value $w$, each player who must be present receives

    $$
    \\frac{w}{p \\binom{p+q}{q}},
    $$

    and each player who must be absent receives $-w / \\left(q \\binom{p+q}{p}\\right)$.

    Parameters
    ----------
    n_players
        Number of players.
    rules
        Rules of the game.

    Returns
    -------
    list[float]
        Shapley value.

    Raises
    ------
    InvalidParameterError
        If some rule has no player present, or has invalid players.

    Notes
    -----
    The time is proportional to the total size of the rules. If every rule has two players present, the game is a
    network: each link is divided equally between its two ends.

    Examples
    --------
    A network with three links, and a fee of 6 that players 0 and 1 pay unless player 2 is there:

    >>> from tucoopy.structured import Rule, rules_shapley
    >>> links = [Rule([0, 1], 10), Rule([1, 2], 4), Rule([0, 2], 2)]
    >>> rules_shapley(3, links)
    [6.0, 7.0, 3.0]
    >>> rules_shapley(3, [*links, Rule([0, 1], -6, absent=[2])])
    [5.0, 6.0, 5.0]
    """
    x = [0.0] * n_players
    for present, absent, value in _groups(rules, n_players):
        p, q = len(present), len(absent)
        ways = comb(p + q, q)
        for i in present:
            x[i] += value / (p * ways)
        for i in absent:
            x[i] -= value / (q * ways)
    return x


def rules_game(n_players: int, rules: Sequence[Rule]) -> ValueFunctionGame:
    """
    Build the game described by the rules.

    The values are computed when they are needed, so building the game is fast. The other functions of the library
    accept it, but most of them go through all coalitions.

    Parameters
    ----------
    n_players
        Number of players.
    rules
        Rules of the game.

    Returns
    -------
    ValueFunctionGame
        TU game.

    Raises
    ------
    InvalidParameterError
        If some rule has no player present, or has invalid players.

    Examples
    --------
    >>> from tucoopy.structured import Rule, rules_game
    >>> g = rules_game(3, [Rule([0, 1], 10), Rule([2], 1, absent=[0])])
    >>> g.value(0b011), g.value(0b110), g.value(0b111)
    (10.0, 1.0, 10.0)
    """
    masks = [
        (sum(1 << i for i in present), sum(1 << i for i in absent), value)
        for present, absent, value in _groups(rules, n_players)
    ]

    def value(S: int) -> float:
        return sum((w for present, absent, w in masks if S & present == present and not S & absent), 0.0)

    return ValueFunctionGame(n_players=n_players, value_fn=value)


__all__ = ["Rule", "rules_game", "rules_shapley"]
