"""
# Algebraic transformations of TU games.

The functions in this module build new games from an existing one by applying
simple algebraic operations to the characteristic function:

- ``scale_game``: multiply all coalition values by a scalar.
- ``shift_game``: add a constant (with TU conventions preserved).
- ``affine_game``: combine scale and shift.

These are useful for normalization, unit changes, and testing linearity /
scale-equivariance properties of solution concepts.
"""

from __future__ import annotations

from ..base.coalition import all_coalitions
from ..base.game import Game
from ..base.types import GameProtocol


def scale_game(game: GameProtocol, factor: float) -> Game:
    """
    Scale a TU game by a multiplicative factor.

    This transformation defines a new game whose characteristic function is

    $$
    (a v)(S) = a \\, v(S),
    $$

    for every coalition $S$, with the TU convention preserved:

    $$
    (a v)(\\varnothing) = 0.
    $$

    Parameters
    ----------
    game : Game
        Original TU game.
    factor : float
        Scaling factor $a$.

    Returns
    -------
    Game
        New scaled game.

    Notes
    -----
    Many solution concepts are *scale-equivariant*. For example,

    - Shapley value
    - Nucleolus
    - Kernel
    - Core

    all scale proportionally when the factor is positive.

    This operation is useful for normalization and for comparing games
    under different units (e.g., cost vs revenue).

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.transforms import scale_game
    >>> scale_game(g, 2.0).value(0b011)
    160.0
    """
    a = float(factor)
    v = {mask: a * game.value(mask) for mask in all_coalitions(game.n_players)}
    v[0] = 0.0
    labels = getattr(game, "player_labels", None)
    return Game(n_players=game.n_players, v=v, player_labels=labels)


def shift_game(game: GameProtocol, constant: float) -> Game:
    """
    Add a constant to all non-empty coalitions of a TU game.

    This transformation defines a new game

    $$
    (v + c)(S) =
        \\begin{cases}
            0, & S = \\varnothing \\\\
            v(S) + c, & S \\neq \\varnothing
        \\end{cases}
    $$

    preserving the TU requirement $v(\\varnothing)=0$.

    Parameters
    ----------
    game : Game
        Original TU game.
    constant : float
        Additive constant $c$.

    Returns
    -------
    Game
        New shifted game.

    Notes
    -----
    This is **not** strategic equivalence, which adds an amount $a_i$ per player,
    i.e. $v(S) + \\sum_{i \\in S} a_i$, and translates the usual solutions by $a$.

    Here every coalition gains the same amount, whatever its size. The Shapley value
    increases by $c/n$ for each player, but the core, the kernel and the nucleolus may
    change in other ways.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.transforms import shift_game
    >>> g2 = shift_game(g, 5.0)
    >>> g2.value(0)  # the empty coalition stays at 0
    0.0
    >>> g2.value(0b011)
    85.0
    """
    c = float(constant)
    v: dict[int, float] = {}
    for mask in all_coalitions(game.n_players):
        v[mask] = 0.0 if mask == 0 else game.value(mask) + c
    v[0] = 0.0
    labels = getattr(game, "player_labels", None)
    return Game(n_players=game.n_players, v=v, player_labels=labels)


def affine_game(game: GameProtocol, factor: float, constant: float) -> Game:
    """
    Apply an affine transformation to the characteristic function of a TU game.

    The new game is defined by

    $$
    (a v + b)(S) =
        \\begin{cases}
            0, & S = \\varnothing \\\\
            a \\, v(S) + b, & S \\neq \\varnothing
        \\end{cases}
    $$

    which combines scaling and translation while preserving the TU convention.

    Parameters
    ----------
    game : Game
        Original TU game.
    factor : float
        Multiplicative factor $a$.
    constant : float
        Additive constant $b$.

    Returns
    -------
    Game
        New affine-transformed game.

    Notes
    -----
    The constant is added to every non-empty coalition, whatever its size, so for
    $b \\ne 0$ this is **not** strategic equivalence. See `shift_game`.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.transforms import affine_game
    >>> g2 = affine_game(g, 2.0, 3.0)
    >>> g2.value(0)  # the empty coalition stays at 0
    0.0
    >>> g2.value(0b011)
    163.0
    """
    a = float(factor)
    b = float(constant)
    v: dict[int, float] = {}
    for mask in all_coalitions(game.n_players):
        v[mask] = 0.0 if mask == 0 else a * game.value(mask) + b
    v[0] = 0.0
    labels = getattr(game, "player_labels", None)
    return Game(n_players=game.n_players, v=v, player_labels=labels)
