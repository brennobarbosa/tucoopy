# Decompositions and transforms

## Harsanyi dividends

Every TU game is a unique linear combination of unanimity games $u_T$, where $u_T(S) = 1$ if
$T \subseteq S$ and $0$ otherwise:

$$
v = \sum_{\emptyset \ne T \subseteq N} d(T)\, u_T,
\qquad
d(T) = \sum_{S \subseteq T} (-1)^{|T|-|S|}\, v(S).
$$

The coefficients $d(T)$ are the **Harsanyi dividends**, i.e. the Mobius transform of $v$.
The Shapley value shares each dividend equally: $\phi_i(v) = \sum_{T \ni i} d(T)/|T|$.

## Derived games

- **Dual**: $v^*(S) = v(N) - v(N \setminus S)$, what $S$ gets once the others have been paid.
- **Subgame**: the same function restricted to coalitions inside $S$.
- **Myerson restriction**: a coalition earns the sum of the values of its connected components
  in a communication graph.
- **Algebra**: scaling, shifting, adding and subtracting games.

```python
from tucoopy import Game
from tucoopy.transforms import dual_game, harsanyi_dividends

g = Game.from_coalitions(n_players=2, values={(0,): 1.0, (1,): 2.0, (0, 1): 5.0})
d = harsanyi_dividends(g)
print(d[0b11])  # 2.0
print(dual_game(g).value(0b01))  # 3.0
```

See [the library page](../library/transforms.md) for the modules.
