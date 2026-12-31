"""Matplotlib figures: what is drawn must be at the right place."""

from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

from tucoopy import Game  # noqa: E402
from tucoopy.base.exceptions import InvalidParameterError  # noqa: E402
from tucoopy.geometry import Core  # noqa: E402
from tucoopy.io.animation_spec import build_animation_spec  # noqa: E402
from tucoopy.solutions import shapley_value  # noqa: E402
from tucoopy.viz import (  # noqa: E402
    plot_segment,
    plot_spec_segment,
    plot_spec_ternary,
    plot_ternary,
)

G2 = Game.from_coalitions(n_players=2, values={1: 1, 2: 2, 3: 6})
G3 = Game.from_coalitions(
    n_players=3,
    values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120},
    player_labels=["Ana", "Bia", "Caio"],
)
ALL_SETS = (
    "imputation",
    "core",
    "epsilon_core",
    "least_core",
    "core_cover",
    "reasonable",
    "kernel_set",
    "prekernel_set",
    "bargaining",
)
ALL_SOLUTIONS = ("shapley", "banzhaf", "normalized_banzhaf", "tau", "nucleolus")
HEIGHT = 3**0.5 / 2


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _line(ax, label):
    return next(ln for ln in ax.get_lines() if ln.get_label() == label)


def _marker(ax, label):
    found = next(c for c in ax.collections if c.get_label() == label)
    return [tuple(p) for p in found.get_offsets()]


def _legend(ax) -> set[str]:
    return {t.get_text() for t in ax.get_legend().get_texts()}


def _spec(game: Game, **kwargs):
    phi = shapley_value(game)
    return build_animation_spec(
        game, series_id="s", allocations=[phi, phi], dt=1.0, include_analysis=False, **kwargs
    )


def test_segment_draws_the_sets_and_the_points() -> None:
    _, ax = plot_segment(G2, points=[[3, 3]], points_by_label={"phi": [2.5, 3.5]})
    ends = sorted(zip(*_line(ax, "core").get_data()))
    assert ends == [pytest.approx((1, 5)), pytest.approx((4, 2))]
    assert _marker(ax, "phi") == [pytest.approx((2.5, 3.5))]
    assert _marker(ax, "points") == [pytest.approx((3, 3))]


def test_segment_draws_a_set_with_a_single_point() -> None:
    _, ax = plot_segment(Game.from_coalitions(n_players=2, values={1: 1, 2: 2, 3: 3}))
    assert _marker(ax, "core") == [pytest.approx((1, 2))]


def test_ternary_uses_the_imputation_triangle_as_axes() -> None:
    corners = {"a": [120, 0, 0], "b": [0, 120, 0], "c": [0, 0, 120], "m": [40, 40, 40]}
    _, ax = plot_ternary(G3, points_by_label=corners, points=[[60, 60, 0]])
    expected = {"a": (0, 0), "b": (1, 0), "c": (0.5, HEIGHT), "m": (0.5, HEIGHT / 3)}
    for label, xy in expected.items():
        assert _marker(ax, label) == [pytest.approx(xy)]
    assert _marker(ax, "points") == [pytest.approx((0.5, 0))]
    texts = {t.get_text() for t in ax.texts}
    assert {"Ana", "Bia", "Caio"} <= texts


def test_ternary_draws_the_core_polygon() -> None:
    _, ax = plot_ternary(G3)
    xs, ys = _line(ax, "core").get_data()
    drawn = {(round(x, 6), round(y, 6)) for x, y in zip(xs, ys)}
    expected = {
        (round((x[1] + x[2] / 2) / 120, 6), round(x[2] * HEIGHT / 120, 6))
        for x in Core(G3).vertices()
    }
    assert drawn == expected and len(expected) >= 3


def test_ternary_with_degenerate_sets() -> None:
    segment = Game.from_coalitions(n_players=3, values={3: 1, 7: 1})
    _, ax = plot_ternary(segment)
    assert len(_line(ax, "core").get_xdata()) == 2
    point = Game.from_coalitions(n_players=3, values={3: 1, 5: 1, 7: 1})
    _, ax = plot_ternary(point)
    assert _marker(ax, "core") == [pytest.approx((0, 0))]
    additive = Game.from_coalitions(n_players=3, values={1: 1, 2: 1, 4: 1, 7: 3})
    _, ax = plot_ternary(additive)
    assert any("degenerate" in t.get_text() for t in ax.texts)


def test_existing_axes_are_reused() -> None:
    fig, axes = plt.subplots(1, 2)
    assert plot_segment(G2, ax=axes[0]) == (fig, axes[0])
    assert plot_ternary(G3, ax=axes[1]) == (fig, axes[1])


@pytest.mark.parametrize("plot, game", [(plot_spec_segment, G2), (plot_spec_ternary, G3)])
def test_plots_from_a_spec(plot, game) -> None:
    pytest.importorskip("scipy")
    _, ax = plot(
        _spec(game), sets=ALL_SETS, solutions=ALL_SOLUTIONS, epsilon=0.5, n_samples=5, seed=0
    )
    assert set(ALL_SOLUTIONS) | {"frame"} | set(ALL_SETS) - {"imputation"} <= _legend(ax)


def test_plots_use_the_analysis_stored_in_the_spec() -> None:
    spec = {
        "schema_version": "0.2.0",
        "game": {
            "n_players": 3,
            "characteristic_function": [{"coalition_mask": 7, "value": 1.0}],
        },
        "analysis": {
            "sets": {
                "core": {"vertices": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                "weber": {"points": [[0, 1, 0]]},
                "kernel_set": {"points": [[0, 0, 1]]},
            },
            "solutions": {"mine": {"allocation": [1, 0, 0]}},
        },
    }
    _, ax = plot_spec_ternary(
        spec, sets=("core", "weber", "kernel_set"), solutions=("mine",), compute_missing=False
    )
    assert _marker(ax, "mine") == [pytest.approx((0, 0))]
    assert _marker(ax, "weber") == [pytest.approx((1, 0))]
    assert _marker(ax, "kernel_set") == [pytest.approx((0.5, HEIGHT))]
    assert len(_line(ax, "core").get_xdata()) == 4


def test_wrong_number_of_players() -> None:
    for plot, game in ((plot_segment, G3), (plot_ternary, G2)):
        with pytest.raises(InvalidParameterError):
            plot(game)
    for plot, game in ((plot_spec_segment, G3), (plot_spec_ternary, G2)):
        with pytest.raises(InvalidParameterError):
            plot(_spec(game))
    with pytest.raises(InvalidParameterError):
        plot_ternary(G3, points=[[1, 2]])
