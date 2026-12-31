"""
# Internal Matplotlib visualization utilities.

What `tucoopy.viz.mpl2` and `tucoopy.viz.mpl3` have in common: the optional import of
Matplotlib, the colors and the names.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..backends.optional_deps import require_module
from ..base.exceptions import InvalidParameterError
from ..base.types import GameProtocol

SET_COLORS = {
    "imputation": "#8a8a8a",
    "core": "#00a383",
    "least_core": "#d03b3b",
    "epsilon_core": "#c98a00",
    "core_cover": "#257de0",
    "reasonable": "#8f5bd6",
}
POINT_STYLES = {
    "shapley": ("#257de0", "o"),
    "nucleolus": ("#f47230", "D"),
    "tau": ("#8f5bd6", "^"),
    "banzhaf": ("#b5377a", "s"),
    "normalized_banzhaf": ("#7d6608", "P"),
    "frame": ("#555555", "X"),
}
# For names that are not above.
OTHER_STYLES = (("#d03b3b", "v"), ("#008a8a", "p"), ("#5a4fcf", "h"), ("#8a5a2b", "*"))


def require_pyplot() -> tuple[Any, Any]:
    """Matplotlib and its `pyplot` module, or an error that says how to install them."""
    matplotlib = require_module("matplotlib", extra="viz", context="tucoopy.viz")
    pyplot = require_module("matplotlib.pyplot", extra="viz", context="tucoopy.viz")
    return matplotlib, pyplot


def as_points(points: Sequence[Sequence[float]] | None, n: int) -> list[list[float]]:
    """Copy of the allocations as lists of floats, after checking that each one has `n` amounts."""
    out = [[float(v) for v in p] for p in points or ()]
    if any(len(p) != n for p in out):
        raise InvalidParameterError("points must contain vectors of length n_players")
    return out


def player_names(game: GameProtocol) -> list[str]:
    """Names of the players, or P1, P2, ... if the game has none."""
    labels = getattr(game, "player_labels", None)
    return [str(name) for name in labels] if labels else [f"P{i + 1}" for i in range(game.n_players)]


def display_name(key: str) -> str:
    """Name of a set or solution in the legend."""
    return "ε-core" if key == "epsilon_core" else key.replace("_", " ")


def nearest_efficient(x: Sequence[float], total: float) -> list[float]:
    """Efficient allocation closest to `x`: everyone gives up, or receives, the same amount."""
    share = (total - sum(x)) / len(x)
    return [v + share for v in x]
