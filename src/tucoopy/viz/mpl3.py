"""
# Matplotlib helpers for 3-player games (ternary plots).

This module provides a static ternary (simplex) plot for $n=3$ TU games:

- draws the imputation simplex as the background triangle,
- overlays core and other set-valued objects as polygons/segments,
- overlays point solutions and custom points.

Warnings
--------
- This module depends on Matplotlib at runtime.
  Install it with `pip install "tucoopy[viz]"`.
- If Matplotlib is not installed, calling any plotting function will raise a
  `MissingOptionalDependencyError`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import cycle
from math import atan2
from typing import Any

from ..base.exceptions import InvalidParameterError
from ..base.types import GameProtocol
from ..geometry.core_set import Core
from ..geometry.imputation_set import imputation_lower_bounds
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

XY = tuple[float, float]
HEIGHT = 3**0.5 / 2
CORNERS: tuple[XY, XY, XY] = ((0.0, 0.0), (1.0, 0.0), (0.5, HEIGHT))


def _point(shares: Sequence[float]) -> XY:
    """Point of the triangle for the share of each player, with a sum of 1."""
    return (
        sum(s * x for s, (x, _) in zip(shares, CORNERS)),
        sum(s * y for s, (_, y) in zip(shares, CORNERS)),
    )


def plot_ternary(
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
    Plot a 3-player TU game on a ternary (simplex) diagram.

    The imputation set is drawn as the background triangle (after the standard
    affine normalization using individual lower bounds). Other sets are drawn
    either as polygons (>=3 vertices), segments (2 vertices), or points.

    Each corner gives the player with that name everything above the individual values of the
    others. The scale of each player is on one side of the triangle, and the short mark next to a
    number shows the direction of the grid line it belongs to.

    An allocation that is not efficient, such as the Banzhaf value, is drawn at the closest
    efficient one.

    Parameters
    ----------
    game
        TU game with n_players=3.
    points
        Optional allocations to overlay as points.
    points_by_label
        Optional mapping {label: allocation} to overlay labeled points.
    point_sets
        Optional mapping {label: allocations} to overlay point clouds.
    sets_vertices
        Optional mapping {label: vertices} for set polygons/segments in R^3.
    show_imputation
        If True, draw the imputation triangle (when feasible).
    show_core
        If True, compute and draw the core polygon (if non-empty).
    ax
        Optional Matplotlib Axes; if omitted, a new figure/axes is created.

    Returns
    -------
    (fig, ax)
        The Matplotlib Figure and Axes used for the plot.

    Raises
    ------
    InvalidParameterError
        If game.n_players != 3.

    Warnings
    --------
    This function requires Matplotlib at runtime (install with
    `pip install "tucoopy[viz]"`).
    """
    _, plt = require_pyplot()
    if game.n_players != 3:
        raise InvalidParameterError("plot_ternary expects n_players=3")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    lower = imputation_lower_bounds(game)
    total = float(game.value(game.grand_coalition))
    spare = total - sum(lower)
    if spare <= 0:
        ax.text(0.5, 0.5, "Imputation set is empty or degenerate.", transform=ax.transAxes, ha="center")
        return ax.figure, ax

    def to_xy(allocations: Sequence[Sequence[float]]) -> list[XY]:
        efficient = [nearest_efficient(x, total) for x in as_points(allocations, 3)]
        return [_point([(xi - li) / spare for xi, li in zip(x, lower)]) for x in efficient]

    _draw_axes(ax, player_names(game), lower, spare)
    if show_imputation:
        ax.fill(*zip(*CORNERS), color="#8a8a8a", alpha=0.10, linewidth=0, label="imputation", zorder=0)

    all_sets: dict[str, Sequence[Sequence[float]]] = {}
    if show_core:
        all_sets["core"] = Core(game).vertices()
    all_sets.update(sets_vertices or {})
    for key, vertices in all_sets.items():
        if vertices:
            _draw_set(ax, str(key), to_xy(vertices))

    _draw_points(
        ax,
        points=to_xy(points or ()),
        by_label={str(key): to_xy([x])[0] for key, x in (points_by_label or {}).items()},
        clouds={str(key): to_xy(xs) for key, xs in (point_sets or {}).items()},
    )
    _draw_legend(ax)
    return ax.figure, ax


def _draw_axes(ax: Any, names: Sequence[str], lower: Sequence[float], spare: float) -> None:
    """Draw the triangle, the grid and the scale of each player."""
    matplotlib, _ = require_pyplot()
    locator = matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])

    ax.fill(*zip(*CORNERS), facecolor="none", edgecolor="#8a8a8a", linewidth=1.5, joinstyle="round", zorder=1.5)
    # Player i has the scale on the side that goes from the corner of `start` to the corner of i,
    # where the third player, `other`, gets the least. The grid lines start there.
    for i, start, other in ((1, 0, 2), (2, 1, 0), (0, 2, 1)):

        def on_side(share: float, i: int = i, start: int = start) -> XY:
            return _point([share if k == i else 1 - share if k == start else 0.0 for k in range(3)])

        # Unit vector of the grid lines, from the corner of `other` to the one of `start`.
        dx = CORNERS[start][0] - CORNERS[other][0]
        dy = CORNERS[start][1] - CORNERS[other][1]
        for value in locator.tick_values(lower[i], lower[i] + spare):
            share = (value - lower[i]) / spare
            if not 0.03 < share < 0.97:
                continue
            x, y = on_side(share)
            length = 1 - share
            ax.plot([x + 0.018 * dx, x], [y + 0.018 * dy, y], color="#8a8a8a", linewidth=1, zorder=1)
            ax.plot([x, x - length * dx], [y, y - length * dy], color="#8a8a8a", linewidth=0.7, alpha=0.35, zorder=1)
            ax.text(x + 0.05 * dx, y + 0.05 * dy, f"{value:g}", ha="center", va="center", fontsize=9, alpha=0.8)

        x, y = on_side(0.5)
        # The arrow points to where the player gets more.
        title, angle = ((f"$\\leftarrow$ {names[i]}", 60), (f"{names[i]} $\\rightarrow$", 0), (f"$\\leftarrow$ {names[i]}", -60))[i]
        ax.text(x + 0.12 * dx, y + 0.12 * dy, title, rotation=angle, ha="center", va="center", alpha=0.8)

    for name, (x, y), (ha, va, sx, sy) in zip(
        names, CORNERS, (("right", "top", -0.02, -0.02), ("left", "top", 0.02, -0.02), ("center", "bottom", 0, 0.03))
    ):
        ax.text(x + sx, y + sy, name, ha=ha, va=va, fontsize=12, fontweight="bold")


def _polygon_order(points: Sequence[XY]) -> list[XY]:
    """Vertices of a convex polygon in the order in which its border goes through them."""
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    return sorted(points, key=lambda p: atan2(p[1] - cy, p[0] - cx))


def _draw_set(ax: Any, key: str, vertices: Sequence[XY]) -> None:
    """Draw a convex set given by its vertices: a polygon, a segment or a single point."""
    color, label = SET_COLORS.get(key, "#257de0"), display_name(key)
    xs, ys = zip(*_polygon_order(vertices))
    if len(vertices) > 2:
        ax.fill(xs, ys, facecolor=(color, 0.22), edgecolor=color, linewidth=2.2, joinstyle="round", label=label, zorder=2)
    elif len(vertices) == 2:
        ax.plot(xs, ys, color=color, linewidth=3, solid_capstyle="round", label=label, zorder=2)
    else:
        ax.scatter(xs, ys, s=40, color=color, label=label, zorder=2)


def _draw_points(
    ax: Any,
    *,
    points: Sequence[XY],
    by_label: Mapping[str, XY],
    clouds: Mapping[str, Sequence[XY]],
) -> None:
    """Draw clouds of points, loose points and named points, in this order, above the sets."""
    others: Iterator[tuple[str, str]] = cycle(OTHER_STYLES)
    for key, cloud in clouds.items():
        if cloud:
            ax.scatter(*zip(*cloud), s=16, alpha=0.45, linewidths=0, color=next(others)[0], label=display_name(key),
                       zorder=4)
    # The border has the color of the background, so that points close to each other can be told apart.
    border = {"edgecolors": [ax.get_facecolor()], "linewidths": 1.2}
    if points:
        ax.scatter(*zip(*points), s=34, color="#555555", label="points", zorder=5, **border)
    for key, xy in by_label.items():
        color, marker = POINT_STYLES.get(key) or next(others)
        ax.scatter(*zip(xy), s=75, color=color, marker=marker, label=display_name(key), zorder=6, **border)


def _draw_legend(ax: Any) -> None:
    """Legend below the drawing, where it does not cover anything."""
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(len(handles), 4), frameon=False)


def plot_spec_ternary(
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
    Plot an AnimationSpec-like object for $n=3$ as a static ternary (simplex) plot.

    Reads sets/solutions from ``spec.analysis`` when available and enabled, and can
    compute missing objects for small $n$. The imputation simplex is rendered as the
    background triangle.

    Parameters
    ----------
    spec
        A spec object (dict-like or attribute-like) with fields:
        ``game`` and optionally ``analysis`` and ``series``.
    sets
        Set labels to plot. ``"imputation"`` controls whether the background
        simplex is drawn.
    solutions
        Solution labels to plot as points.
    series_id, frame_index, t
        Frame selection parameters for plotting a highlighted "frame" allocation.
    use_analysis
        If True, try using ``spec.analysis`` entries for sets/solutions.
    compute_missing
        If True, compute sets/solutions that are not present in analysis.
    epsilon
        Epsilon value used when computing ``epsilon_core`` (if needed).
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
        If the game in ``spec`` does not have ``n_players=3``.

    Warnings
    --------
    This function requires Matplotlib at runtime (install with
    `pip install "tucoopy[viz]"`).
    """
    layers = spec_layers(
        spec,
        n_players=3,
        context="plot_spec_ternary",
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
    # The imputation set is always the whole triangle, which `plot_ternary` draws.
    layers.sets_vertices.pop("imputation", None)
    return plot_ternary(
        layers.game,
        points_by_label=layers.points_by_label,
        point_sets=layers.point_sets,
        sets_vertices=layers.sets_vertices,
        show_imputation="imputation" in sets,
        show_core=False,  # the core, when asked for, is already in the layers
        ax=ax,
    )


__all__ = ["plot_ternary", "plot_spec_ternary"]
