# Visualization with Matplotlib

`tucoopy.viz` draws static figures of games with 2 or 3 players. It needs Matplotlib: `pip install "tucoopy[viz]"`.

## Two players

Ana and Bia make 100 together. Alone, Ana makes 40 and Bia makes 20.

```python
from tucoopy import Game
from tucoopy.solutions import nucleolus, shapley_value
from tucoopy.viz import plot_segment, plot_ternary

deal = Game.from_coalitions(
    n_players=2,
    values={(0,): 40.0, (1,): 20.0, (0, 1): 100.0},
    player_labels=["Ana", "Bia"],
)
fig, ax = plot_segment(deal, points_by_label={"shapley": shapley_value(deal), "equal split": [50, 50]})
```

![A ruler with the amount of Ana below and the amount of Bia above](../assets/viz-two-players.png){ width="640" }

Each position is a split: read what Ana gets on the scale below, and what Bia gets on the one above. In the shaded parts, one of them would get more alone. What is left is the core, which here is the same as the set of imputations.

## Three players

Now there are three partners, and each pair could also work without the third.

```python
partners = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
    player_labels=["Ana", "Bia", "Caio"],
)
fig, ax = plot_ternary(
    partners,
    points_by_label={"shapley": shapley_value(partners), "nucleolus": nucleolus(partners).x},
)
```

![A triangle with the core, the Shapley value and the nucleolus](../assets/viz-three-players.png){ width="520" }

Each point of the triangle is a split, and a player gets more the closer the point is to the corner with their name. To read an amount, follow the grid line in the direction of the short mark next to the number.

## Other sets and points

Both functions accept `sets_vertices` for sets given by their vertices, `point_sets` for clouds of points, and `ax` to draw in a figure that already exists. An allocation that is not efficient, such as the Banzhaf value in some games, appears at the closest efficient one.

`plot_spec_segment` and `plot_spec_ternary` start from a file exported as an [animation spec](animation_spec.md).

See all the parameters in the API reference: [mpl2](../reference/viz/mpl2.md) and [mpl3](../reference/viz/mpl3.md).

For interactive figures in the browser, use [`tucoopjs`](https://brennobarbosa.github.io/tucoopjs/guides/python/). It draws games with 2 to 4 players and accepts the same file.
