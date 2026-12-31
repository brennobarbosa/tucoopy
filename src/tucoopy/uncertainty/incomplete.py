"""
# Incomplete games.

An incomplete game gives the value of some coalitions and says nothing about the others (Willson, 1993). To
conclude something, we need an assumption about the values that are missing. For example, if joining forces never
hurts, the game is superadditive, and a coalition is worth at least the sum of its parts.

An **extension** is a complete game with the known values that satisfies the assumptions. The functions of this
module consider all extensions at once:

- [`has_extension`][tucoopy.uncertainty.incomplete.has_extension]: do the known values agree with the assumptions?
- [`value_bounds`][tucoopy.uncertainty.incomplete.value_bounds]: how much can each coalition be worth?
- [`shapley_bounds`][tucoopy.uncertainty.incomplete.shapley_bounds]: how much can each player receive?
- [`check_stability`][tucoopy.uncertainty.incomplete.check_stability]: is an allocation in the core, whatever the
  missing values are?
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from math import factorial, inf, isfinite
from typing import Any, Literal, cast

from ..base._checks import check_length, check_max_players
from ..base.coalition import (
    all_coalitions,
    coalition_sums,
    grand_coalition,
    mask_from_players,
    size,
    subcoalitions,
)
from ..base.config import DEFAULT_LP_TOL
from ..base.exceptions import InvalidGameError, InvalidParameterError
from ..base.game import Game
from ..base.tolerance import margin
from ._extensions import ExtensionProgram

Assumption = Literal["monotonic", "superadditive", "convex"]
ASSUMPTIONS: frozenset[str] = frozenset({"monotonic", "superadditive", "convex"})


@dataclass(frozen=True)
class IncompleteGame:
    """
    Game in which only some coalitions have a known value.

    The functions made for complete games do not accept it, so a missing value is never taken for zero.

    Attributes
    ----------
    n_players
        Number of players.
    known
        Known values. As in [`Game`][tucoopy.base.game.Game], each coalition is a bitmask or a group of players. The
        empty coalition is worth zero and may be left out.
    assume
        What is assumed about the game, in one word or in a list:

        - `"monotonic"`: a coalition is worth at least as much as any part of it.
        - `"superadditive"`: two separate coalitions are worth at least as much together as apart.
        - `"convex"`: the larger the coalition, the more a new player adds to it.
    player_labels
        Names of the players, if any.

    Raises
    ------
    InvalidGameError
        If the known values are not valid for a game.
    InvalidParameterError
        If some assumption is unknown, or none is given.

    Examples
    --------
    >>> from tucoopy.uncertainty import IncompleteGame
    >>> g = IncompleteGame(3, {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100})
    >>> g.unknown
    [5, 6]
    """

    n_players: int
    known: Mapping[Any, float]
    assume: Assumption | Iterable[Assumption] = "superadditive"
    player_labels: list[str] | None = None

    def __post_init__(self) -> None:
        game = Game.from_coalitions(n_players=self.n_players, values=self.known, player_labels=self.player_labels)
        assume = frozenset([self.assume] if isinstance(self.assume, str) else self.assume)
        if not assume or assume - ASSUMPTIONS:
            raise InvalidParameterError(f"assume must have at least one of: {', '.join(sorted(ASSUMPTIONS))}")
        object.__setattr__(self, "known", dict(sorted(game.v.items())))
        object.__setattr__(self, "assume", assume)

    @property
    def grand_coalition(self) -> int:
        """Bitmask with all players."""
        return grand_coalition(self.n_players)

    @property
    def unknown(self) -> list[int]:
        """Coalitions whose value is not known, as bitmasks."""
        return [S for S in all_coalitions(self.n_players) if S not in self.known]

    def reveal(self, coalition: int | Iterable[int], value: float) -> IncompleteGame:
        """
        Return the game after the value of one more coalition becomes known.

        Parameters
        ----------
        coalition
            Coalition, as a bitmask or a group of players.
        value
            Its value.

        Returns
        -------
        IncompleteGame
            New game. The original does not change.
        """
        S = coalition if isinstance(coalition, int) else mask_from_players(coalition)
        return replace(self, known={**self.known, S: value})


@dataclass(frozen=True)
class ValueBounds:
    """
    Smallest and largest value of each coalition among all extensions.

    Each bound is reached by some extension, but usually not all at the same time.

    Attributes
    ----------
    n_players
        Number of players.
    lower
        Smallest value of each coalition, in the order of the bitmasks. It is `-inf` if there is no limit.
    upper
        Largest value of each coalition. It is `inf` if there is no limit.
    player_labels
        Names of the players, if any.
    """

    n_players: int
    lower: list[float]
    upper: list[float]
    player_labels: list[str] | None = None

    def lower_game(self) -> Game:
        """
        Build the game with the smallest values, called the **lower game**.

        Raises
        ------
        InvalidGameError
            If some coalition has no lower limit.
        """
        return self._game(self.lower, "lower")

    def upper_game(self) -> Game:
        """
        Build the game with the largest values, called the **upper game**.

        An allocation in its core is in the core of every extension.

        Raises
        ------
        InvalidGameError
            If some coalition has no upper limit.
        """
        return self._game(self.upper, "upper")

    def _game(self, values: list[float], side: str) -> Game:
        free = next((S for S, v in enumerate(values) if not isfinite(v)), None)
        if free is not None:
            raise InvalidGameError(f"coalition mask {free} has no {side} limit; more known values are needed")
        return Game(self.n_players, dict(enumerate(values)), self.player_labels)


@dataclass(frozen=True)
class StabilityCheck:
    """
    Answer of [`check_stability`][tucoopy.uncertainty.incomplete.check_stability].

    Attributes
    ----------
    stable
        `"always"` if the allocation is in the core of every extension, `"sometimes"` if it is in the core of some
        of them, and `"never"` if it is in none.
    reason
        Explanation of the answer.
    coalitions
        If the answer is `"never"`, the coalitions with a known value above what they receive. If it is
        `"sometimes"`, the ones whose value decides the matter, starting with the one that could gain most by leaving.
    """

    stable: Literal["always", "sometimes", "never"]
    reason: str
    coalitions: list[int]


def _inconsistent() -> InvalidGameError:
    return InvalidGameError("no game has these known values and satisfies the assumptions")


def _margin(game: IncompleteGame, tol: float) -> float:
    return margin(tol, max(map(abs, game.known.values())))


def _smallest_values(game: IncompleteGame, tol: float) -> list[float] | None:
    """
    Smallest value of each coalition in superadditive or monotonic games, or `None` if there is no extension.

    From the smallest coalitions to the largest, the value has to be at least that of the best division into two parts,
    or of the best part. The result is itself an extension, unless some value has no limit.
    """
    floor = 0.0 if "monotonic" in game.assume else -inf
    eps = _margin(game, tol)
    low = [0.0] * (1 << game.n_players)
    for S in range(1, len(low)):
        if "superadditive" in game.assume:
            # The part with the first player is enough, because the order of the two parts does not matter.
            first = S & -S
            parts = [low[first | A] + low[S & ~(first | A)] for A in subcoalitions(S & ~first) if first | A != S]
        else:
            parts = [low[S & ~(1 << i)] for i in range(game.n_players) if S >> i & 1]
        low[S] = max([floor, *parts])
        if S in game.known:
            if low[S] > game.known[S] + eps:
                return None
            low[S] = game.known[S]
    return low


def _largest_values(game: IncompleteGame, low: list[float]) -> list[float]:
    """
    Largest value of each coalition in superadditive or monotonic games, given the smallest ones.

    If $T$ is known and contains $S$, then $v(S)$ is at most $v(T)$. In a superadditive game, the players of $T$ who are
    not in $S$ take at least their smallest value from it.
    """
    superadditive = "superadditive" in game.assume
    high = [inf] * len(low)
    for T, value in game.known.items():
        for S in subcoalitions(T):
            others = low[T & ~S] if superadditive else 0.0
            high[S] = min(high[S], value - others)
    return [game.known.get(S, v) for S, v in enumerate(high)]


def has_extension(game: IncompleteGame, *, tol: float = DEFAULT_LP_TOL, max_players: int = 8) -> bool:
    """
    Check if some complete game has the known values and satisfies the assumptions.

    Parameters
    ----------
    game
        Incomplete game.
    tol
        Tolerance for comparing values.
    max_players
        Largest number of players accepted.

    Returns
    -------
    bool
        Whether there is an extension.

    Notes
    -----
    Convex games need a linear program. The others do not.

    Examples
    --------
    Two pairs worth 60 cannot fit in a convex game in which all three are worth 100, because player 1 adds 60 to
    player 0 alone and only 40 to players 0 and 2:

    >>> from tucoopy.uncertainty import IncompleteGame, has_extension
    >>> known = {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 2): 60, (0, 1, 2): 100}
    >>> has_extension(IncompleteGame(3, known, assume="superadditive"))
    True
    >>> has_extension(IncompleteGame(3, known, assume="convex"))
    False
    """
    check_max_players(game.n_players, max_players, context="has_extension")
    if "convex" in game.assume:
        return _program(game, _margin(game, tol)).is_feasible()
    return _smallest_values(game, tol) is not None


def value_bounds(game: IncompleteGame, *, tol: float = DEFAULT_LP_TOL, max_players: int = 8) -> ValueBounds:
    """
    Compute the smallest and the largest value of each coalition among all extensions.

    Parameters
    ----------
    game
        Incomplete game.
    tol
        Tolerance for comparing values.
    max_players
        Largest number of players accepted.

    Returns
    -------
    ValueBounds
        Limits of each coalition.

    Raises
    ------
    InvalidGameError
        If the known values contradict the assumptions.

    Notes
    -----
    In a superadditive game, the smallest value of $S$ is that of its best division into known coalitions, and

    $$
    \\overline{v}(S) = \\min_{T \\supseteq S,\\; T \\text{ known}} \\left( v(T) - \\underline{v}(T \\setminus S) \\right).
    $$

    Superadditive and monotonic games take $O(3^n)$ operations and no linear program. Convex games need two programs for
    each missing value, which takes about a second with 7 players and much longer after that.

    Examples
    --------
    Players 0 and 1 make 60 together, and all three make 100. The other pairs were never tried:

    >>> from tucoopy.uncertainty import IncompleteGame, value_bounds
    >>> g = IncompleteGame(3, {(0,): 10, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100})
    >>> bounds = value_bounds(g)
    >>> bounds.lower[0b101], bounds.upper[0b101]
    (10.0, 100.0)
    >>> bounds.lower[0b110], bounds.upper[0b110]
    (0.0, 90.0)
    """
    check_max_players(game.n_players, max_players, context="value_bounds")
    if "convex" in game.assume:
        program = _feasible_program(game, tol)
        limits = [program.limits({S: 1.0}) for S in all_coalitions(game.n_players)]
        lower, upper = [low for low, _ in limits], [high for _, high in limits]
    else:
        smallest = _smallest_values(game, tol)
        if smallest is None:
            raise _inconsistent()
        lower, upper = smallest, _largest_values(game, smallest)
    return ValueBounds(game.n_players, lower, upper, game.player_labels)


def shapley_bounds(
    game: IncompleteGame, *, tol: float = DEFAULT_LP_TOL, max_players: int = 8
) -> list[tuple[float, float]]:
    """
    Compute the smallest and the largest **Shapley value** of each player among all extensions.

    The Shapley value is a weighted sum of the values of the coalitions, so each limit is a linear program over the
    missing values.

    Parameters
    ----------
    game
        Incomplete game.
    tol
        Tolerance for comparing values.
    max_players
        Largest number of players accepted.

    Returns
    -------
    list[tuple[float, float]]
        Limits for each player. They are infinite if the known values are not enough.

    Raises
    ------
    InvalidGameError
        If the known values contradict the assumptions.

    Notes
    -----
    The limits of different players are usually not reached at the same time, because the sum has to be $v(N)$.

    Examples
    --------
    >>> from tucoopy.uncertainty import IncompleteGame, shapley_bounds
    >>> g = IncompleteGame(3, {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100})
    >>> [(round(low, 2), round(high, 2)) for low, high in shapley_bounds(g)]
    [(10.0, 60.0), (10.0, 60.0), (13.33, 46.67)]

    If players 0 and 2 try working together and make 40, the limits get closer:

    >>> [(round(low, 2), round(high, 2)) for low, high in shapley_bounds(g.reveal([0, 2], 40))]
    [(16.67, 50.0), (30.0, 46.67), (20.0, 36.67)]
    """
    check_max_players(game.n_players, max_players, context="shapley_bounds")
    program = _feasible_program(game, tol)
    n = game.n_players
    weight = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]

    def gain(i: int) -> dict[int, float]:
        """Weight of each coalition in the Shapley value of player `i`."""
        return {S: weight[size(S) - 1] if S >> i & 1 else -weight[size(S)] for S in all_coalitions(n)}

    return [program.limits(gain(i)) for i in range(n)]


def check_stability(
    game: IncompleteGame, x: Iterable[float], *, tol: float = DEFAULT_LP_TOL, max_players: int = 8
) -> StabilityCheck:
    """
    Check if an allocation is in the core, considering all extensions.

    Parameters
    ----------
    game
        Incomplete game. The value of the grand coalition must be known.
    x
        Allocation.
    tol
        Tolerance for comparing values.
    max_players
        Largest number of players accepted.

    Returns
    -------
    StabilityCheck
        `"always"`, `"sometimes"` or `"never"`, with the reason and the coalitions involved.

    Raises
    ------
    InvalidGameError
        If the known values contradict the assumptions.
    InvalidParameterError
        If $v(N)$ is not known, or `x` has the wrong length.

    Notes
    -----
    The allocation is stable in every extension if $x(S) \\ge \\overline{v}(S)$ for all $S$, because some extension
    reaches each upper bound. It is stable in some extension if there is one with $v(S) \\le x(S)$ for all $S$.

    Examples
    --------
    >>> from tucoopy.uncertainty import IncompleteGame, check_stability
    >>> g = IncompleteGame(3, {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100})
    >>> check_stability(g, [40, 40, 20]).stable
    'sometimes'

    The answer depends on coalitions 5 (players 0 and 2) and 6 (players 1 and 2). If they turn out to be worth 50
    and 30, the doubt is over:

    >>> check_stability(g, [40, 40, 20]).coalitions
    [5, 6]
    >>> check_stability(g.reveal([0, 2], 50).reveal([1, 2], 30), [40, 40, 20]).stable
    'always'
    """
    payoffs = [float(xi) for xi in x]
    check_length(payoffs, game.n_players)
    N = game.grand_coalition
    if N not in game.known:
        raise InvalidParameterError("the value of the grand coalition must be known")
    bounds = value_bounds(game, tol=tol, max_players=max_players)
    received = coalition_sums(payoffs, n_players=game.n_players)
    eps = margin(tol, max(*map(abs, payoffs), *map(abs, game.known.values())))

    def above(limit: Callable[[int], float]) -> list[int]:
        """Coalitions that receive less than `limit`, starting with the largest difference."""
        gap = {S: limit(S) - received[S] for S in range(1, N)}
        return sorted((S for S in gap if gap[S] > eps), key=lambda S: -gap[S])

    if abs(received[N] - game.known[N]) > eps:
        return StabilityCheck("never", "the payoffs do not add up to v(N)", [])
    objections = above(lambda S: game.known.get(S, -inf))
    if objections:
        return StabilityCheck("never", "some known coalition receives less than its value", objections)
    doubts = above(lambda S: bounds.upper[S])
    if not doubts:
        return StabilityCheck("always", "no coalition can be worth more than it receives", [])
    if not _some_extension_below(game, bounds, received, eps):
        return StabilityCheck("never", "in every extension, some coalition receives less than its value", [])
    return StabilityCheck("sometimes", "it depends on values that are not known", doubts)


def _some_extension_below(game: IncompleteGame, bounds: ValueBounds, received: list[float], eps: float) -> bool:
    """Whether some extension has every coalition worth at most what it receives."""
    if any(low > r + eps for low, r in zip(bounds.lower, received, strict=True)):
        return False
    if "convex" not in game.assume:
        return True  # The smallest values are an extension. Those without a limit can be as low as needed.
    return _program(game, eps).is_feasible(at_most={S: received[S] for S in game.unknown})


def _program(game: IncompleteGame, eps: float) -> ExtensionProgram:
    assume = cast("frozenset[str]", game.assume)  # __post_init__ turns the single word or the list into a set
    return ExtensionProgram(game.n_players, game.known, assume, eps)


def _feasible_program(game: IncompleteGame, tol: float) -> ExtensionProgram:
    program = _program(game, _margin(game, tol))
    if not program.is_feasible():
        raise _inconsistent()
    return program


__all__ = [
    "IncompleteGame",
    "StabilityCheck",
    "ValueBounds",
    "check_stability",
    "has_extension",
    "shapley_bounds",
    "value_bounds",
]
