"""Sets and solutions to draw from a spec: the ones it brings, and the ones that have to be computed."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, cast

from ..base.exceptions import InvalidParameterError
from ..base.types import GameProtocol
from ..geometry.bargaining_set import BargainingSet
from ..geometry.core_cover_set import CoreCover
from ..geometry.core_set import Core
from ..geometry.epsilon_core_set import EpsilonCore
from ..geometry.imputation_set import ImputationSet
from ..geometry.kernel_set import KernelSet, PreKernelSet
from ..geometry.least_core_set import LeastCore
from ..geometry.reasonable_set import ReasonableSet
from ..geometry.weber_set import weber_marginal_vectors
from ..io.game_spec import (
    analysis_sets,
    analysis_solutions,
    game_from_animation_spec,
    get_field,
    select_frame_allocation,
)
from ..solutions.banzhaf import banzhaf_value, normalized_banzhaf_value
from ..solutions.shapley import shapley_value
from ..solutions.solve import solve
from ..solutions.tau import tau_value
from .utils import as_points

Allocations = list[list[float]]

POLYTOPES: dict[str, Any] = {
    "imputation": ImputationSet,
    "core": Core,
    "core_cover": CoreCover,
    "reasonable": ReasonableSet,
    "least_core": LeastCore,
}
SAMPLED: dict[str, Any] = {
    "prekernel_set": PreKernelSet,
    "kernel_set": KernelSet,
    "bargaining": BargainingSet,
}
VALUES: dict[str, Any] = {
    "shapley": shapley_value,
    "banzhaf": banzhaf_value,
    "normalized_banzhaf": normalized_banzhaf_value,
    "tau": tau_value,
}


class SpecLayers(NamedTuple):
    """What to draw, in the format of the parameters of `plot_segment` and `plot_ternary`."""

    game: GameProtocol
    sets_vertices: dict[str, Allocations]
    point_sets: dict[str, Allocations]
    points_by_label: dict[str, list[float]]


def spec_layers(
    spec: Any,
    *,
    n_players: int,
    context: str,
    sets: Sequence[str],
    solutions: Sequence[str],
    series_id: str | None,
    frame_index: int | None,
    t: float | None,
    use_analysis: bool,
    compute_missing: bool,
    epsilon: float | None,
    n_samples: int,
    seed: int | None,
) -> SpecLayers:
    """Read from the spec, or compute, each set and solution asked for. See `plot_spec_segment`."""
    game = game_from_animation_spec(spec)
    if game.n_players != n_players:
        raise InvalidParameterError(f"{context} expects n_players={n_players}")
    layers = SpecLayers(game, {}, {}, {})

    frame = select_frame_allocation(spec, series_id=series_id, frame_index=frame_index, t=t)
    if frame is not None:
        layers.points_by_label["frame"] = frame

    stored_sets = analysis_sets(spec) if use_analysis else None
    for key in map(str, sets):
        stored = get_field(stored_sets, key)
        points, vertices = get_field(stored, "points"), get_field(stored, "vertices")
        if points is not None:
            layers.point_sets[key] = as_points(points, n_players)
        elif vertices is not None:
            layers.sets_vertices[key] = as_points(vertices, n_players)
        elif not compute_missing:
            continue
        elif key in POLYTOPES:
            layers.sets_vertices[key] = POLYTOPES[key](game).vertices()
        elif key in SAMPLED:
            layers.point_sets[key] = SAMPLED[key](game).sample_points(n_samples=int(n_samples), seed=seed)
        elif key == "weber":
            layers.point_sets[key] = weber_marginal_vectors(game)
        elif key == "epsilon_core":
            eps = epsilon if epsilon is not None else get_field(stored, "epsilon")
            if eps is not None:
                layers.sets_vertices[key] = EpsilonCore(game, float(eps)).vertices()

    stored_solutions = analysis_solutions(spec) if use_analysis else None
    for key in map(str, solutions):
        x = get_field(get_field(stored_solutions, key), "allocation")
        if x is None and compute_missing:
            x = VALUES[key](game) if key in VALUES else solve(game, method=cast(Any, key)).x
        if x is not None:
            layers.points_by_label[key] = [float(v) for v in x]
    return layers
