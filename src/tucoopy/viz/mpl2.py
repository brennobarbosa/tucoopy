"""
# Matplotlib helpers for 2-player games.

This module draws a TU game with $n=2$ on a line, where each point is a split of $v(N)$:

- draws the imputation set and the core as line segments,
- adds point solutions (e.g. Shapley, Banzhaf, tau) and custom points,
- can read either a `tucoopy.base.game.Game` directly or a spec-like dict
  (compatible with the JSON contract used by the JS demo).

Warnings
--------
- This module depends on Matplotlib at runtime.
  Install it with `pip install "tucoopy[viz]"`.
- If Matplotlib is not installed, calling any plotting function will raise a
  `MissingOptionalDependencyError`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import cycle
from typing import Any

from ..base.exceptions import InvalidParameterError
from ..base.types import GameProtocol
from ..geometry.core_set import Core
from ..geometry.imputation_set import ImputationSet
from ._spec import spec_layers
from .utils import (
    OTHER_STYLES,
    POINT_STYLES,
    SET_COLORS,
    as_points,
    display_name,
    nearest_efficient,
    player_names,
    require_pyplot,
)


def plot_segment(
    game: GameProtocol,
    *,
    points: Sequence[Sequence[float]] | None = None,
    points_by_label: Mapping[str, Sequence[float]] | None = None,
    point_sets: Mapping[str, Sequence[Sequence[float]]] | None = None,
    sets_vertices: Mapping[str, Sequence[Sequence[float]]] | None = None,
    show_imputation: bool = True,
    show_core: bool = True,
    ax=None,
):
    """
    Plot the sets and solutions of a game with 2 players, one in each row, on a common scale.

    With 2 players, a split is a single number: what the first one gets. The second one gets the
    rest, and has the scale above, read from the right. In the shaded parts, one of the players
    would get more alone.

    An allocation that is not efficient is drawn at the closest efficient one.

    Parameters
    ----------
    game
        TU game with n_players=2.
    points
        Optional list of allocations to plot on top.
    points_by_label
        Optional mapping {label: allocation}.
    point_sets
        Optional mapping {label: allocations} to plot as point clouds.
    sets_vertices
        Optional mapping {label: vertices} for sets drawn as segments.
    show_imputation
        If True, draw the imputation segment.
    show_core
        If True, draw the core segment (if non-empty).
    ax
        Optional Matplotlib Axes; if omitted, a new figure/axes is created.

    Returns
    -------
    (fig, ax)
        The Matplotlib Figure and Axes used for the plot.

    Raises
    ------
    InvalidParameterError
        If game.n_players != 2.

    Warnings
    --------
    This function requires Matplotlib at runtime (install with
    `pip install "tucoopy[viz]"`).
    """
    _, plt = require_pyplot()
    if game.n_players != 2:
        raise InvalidParameterError("plot_segment expects n_players=2")
    total = float(game.value(game.grand_coalition))

    def first_amounts(allocations: Sequence[Sequence[float]]) -> list[float]:
        return sorted(nearest_efficient(x, total)[0] for x in as_points(allocations, 2))

    sets: dict[str, Sequence[Sequence[float]]] = {}
    if show_imputation:
        sets["imputation"] = ImputationSet(game).vertices()
    if show_core:
        sets["core"] = Core(game).vertices()
    sets.update(sets_vertices or {})
    # Sets with the same ends, such as the core and the imputation set, share a row.
    names_by_ends: dict[tuple[float, float], list[str]] = {}
    for key, vertices in sets.items():
        if vertices:
            amounts = first_amounts(vertices)
            names_by_ends.setdefault((round(amounts[0], 9), round(amounts[-1], 9)), []).append(str(key))
    clouds = {str(key): first_amounts(xs) for key, xs in (point_sets or {}).items() if xs}
    if points:
        clouds["points"] = first_amounts(points)
    named = {str(key): first_amounts([x])[0] for key, x in (points_by_label or {}).items()}

    rows = [", ".join(map(display_name, keys)) for keys in names_by_ends.values()]
    rows += map(display_name, [*clouds, *named])
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 1.6 + 0.42 * len(rows)), layout="constrained")
    row = iter(range(len(rows)))

    alone = [float(game.value(1)), float(game.value(2))]
    drawn = [a for ends in names_by_ends for a in ends] + [a for xs in clouds.values() for a in xs]
    left = min([0.0, total, alone[0], total - alone[1], *drawn, *named.values()])
    right = max([0.0, total, alone[0], total - alone[1], *drawn, *named.values()])
    refusal = {"color": SET_COLORS["least_core"], "alpha": 0.10, "linewidth": 0, "zorder": 0}
    ax.axvspan(left, alone[0], **refusal)
    ax.axvspan(total - alone[1], right, **refusal)
    if alone[0] > left or total - alone[1] < right:
        ax.annotate("shaded: someone gets more alone", (1, 0), xycoords="axes fraction", xytext=(0, -34),
                    textcoords="offset points", ha="right", fontsize=9, alpha=0.7)

    for (start, end), keys in names_by_ends.items():
        y = next(row)
        color = SET_COLORS.get(keys[-1], "#257de0")
        # A set with a single point only shows with round caps, which would make the others look longer.
        cap = "round" if start == end else "butt"
        ax.plot([start, end], [y, y], color=color, linewidth=9, solid_capstyle=cap, zorder=2)
    for amounts in clouds.values():
        ax.scatter(amounts, [next(row)] * len(amounts), s=30, color="#555555", alpha=0.45, linewidths=0, zorder=3)
    others = cycle(OTHER_STYLES)
    for key, amount in named.items():
        y = next(row)
        color, marker = POINT_STYLES.get(key) or next(others)
        ax.scatter([amount], [y], s=75, color=color, marker=marker, zorder=3)
        ax.annotate(f"{amount:.4g} + {total - amount:.4g}", (amount, y), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9)

    names = player_names(game)
    margin = 0.02 * ((right - left) or 1.0)
    ax.set_xlim(left - margin, right + margin)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"{names[0]} $\\rightarrow$")
    # What one player gets, the other does not: the same position, read from the right.
    other_scale = ax.secondary_xaxis("top", functions=(lambda x: total - x, lambda x: total - x))
    other_scale.set_xlabel(f"$\\leftarrow$ {names[1]}")
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["left", "right"]].set_visible(False)
    return ax.figure, ax


def plot_spec_segment(
    spec: Any,
    *,
    sets: Sequence[str] = ("imputation", "core"),
    solutions: Sequence[str] = ("shapley",),
    series_id: str | None = None,
    frame_index: int | None = 0,
    t: float | None = None,
    use_analysis: bool = True,
    compute_missing: bool = True,
    epsilon: float | None = None,
    n_samples: int = 200,
    seed: int | None = None,
    ax=None,
):
    """
    Plot an AnimationSpec-like object for $n=2$ as a static segment plot.

    This is a convenience wrapper that:

    1. builds a ``Game`` from ``spec.game``,
    2. reads precomputed sets/solutions from ``spec.analysis`` (if enabled), and
    3. optionally computes missing objects for small $n$.

    Parameters
    ----------
    spec
        A spec object (dict-like or attribute-like) with fields:
        ``game`` and optionally ``analysis`` and ``series``.
    sets
        Set labels to plot (e.g. ``("imputation", "core", "epsilon_core")``).
        Some sets may be drawn from vertices; others may be drawn as point clouds.
    solutions
        Solution labels to plot as points (e.g. ``("shapley", "tau")``).
    series_id, frame_index, t
        Frame selection parameters for plotting a highlighted "frame" allocation
        from ``spec.series`` (if present).
    use_analysis
        If True, try using ``spec.analysis.sets`` and ``spec.analysis.solutions``.
    compute_missing
        If True, compute sets/solutions that are not present in analysis.
    epsilon
        Epsilon value used when computing ``epsilon_core`` (if needed).
        If omitted, tries to read it from analysis when available.
    n_samples
        Sample size for sampling-based sets (kernel/prekernel/bargaining).
    seed
        Random seed for sampling-based sets.
    ax
        Optional Matplotlib Axes.

    Returns
    -------
    (fig, ax)
        The Matplotlib Figure and Axes used for the plot.

    Raises
    ------
    InvalidParameterError
        If the game in ``spec`` does not have ``n_players=2``.

    Warnings
    --------
    This function requires Matplotlib at runtime (install with
    `pip install "tucoopy[viz]"`).
    """
    layers = spec_layers(
        spec,
        n_players=2,
        context="plot_spec_segment",
        sets=sets,
        solutions=solutions,
        series_id=series_id,
        frame_index=frame_index,
        t=t,
        use_analysis=use_analysis,
        compute_missing=compute_missing,
        epsilon=epsilon,
        n_samples=n_samples,
        seed=seed,
    )
    return plot_segment(
        layers.game,
        points_by_label=layers.points_by_label,
        point_sets=layers.point_sets,
        sets_vertices=layers.sets_vertices,
        show_imputation="imputation" in sets,
        show_core=False,  # the core, when asked for, is already in the layers
        ax=ax,
    )


__all__ = ["plot_segment", "plot_spec_segment"]
