"""Argument checks shared by the subpackages, so that the same mistake gives the same message."""

from __future__ import annotations

from collections.abc import Sequence, Sized
from math import isfinite

from .exceptions import InvalidGameError, InvalidParameterError, NotSupportedError
from .types import GameProtocol, require_tabular_game


def check_length(x: Sized, n_players: int, *, name: str = "x", per: str = "player") -> None:
    if len(x) != n_players:
        raise InvalidParameterError(
            f"{name} must have one entry per {per} (expected {n_players}, got {len(x)})"
        )


def check_finite(x: Sequence[float], *, name: str = "x") -> None:
    """Reject `nan` and infinite values, for which every comparison with a limit may seem to hold."""
    if not all(map(isfinite, x)):
        raise InvalidParameterError(f"{name} must have finite values (got {list(x)})")


def check_max_players(
    n_players: int, limit: int | None, *, context: str, parameter: str = "max_players"
) -> None:
    if limit is not None and n_players > int(limit):
        raise NotSupportedError(
            f"{context}: the cost grows exponentially with the number of players, and the limit "
            f"is {limit} (got {n_players}). Pass a larger `{parameter}` to run it anyway."
        )


def check_complete(game: GameProtocol, *, context: str) -> None:
    """Require the value of every coalition to be given explicitly."""
    v = require_tabular_game(game, context=context).v
    missing = next((S for S in range(1 << game.n_players) if S not in v), None)
    if missing is not None:
        raise InvalidGameError(
            f"{context}: the value of every coalition must be given (missing mask {missing})"
        )
