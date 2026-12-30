# Power in simple games

In a simple game, a power index measures how often a player can change the outcome.
Player $i$ is **critical** in a winning coalition $S$ if $S \setminus \{i\}$ is losing.

| Index | What it counts |
|---|---|
| Shapley-Shubik | orders in which $i$ turns a losing coalition into a winning one |
| Banzhaf | coalitions in which $i$ is critical |
| Coleman | critical coalitions relative to winning (prevent) or losing (initiate) ones |
| Johnston | critical coalitions, shared among all their critical players |
| Deegan-Packel | minimal winning coalitions, shared equally among members |
| Holler (public good) | minimal winning coalitions containing $i$ |
| Rae | coalitions whose outcome agrees with $i$'s vote |
| Koenig-Brauninger | share of winning coalitions that contain $i$ |

Weight is not power: with weights $(50, 49, 1)$ and quota $51$, the players with 49 votes and
with 1 vote have the same power.

```python
from tucoopy.games import weighted_voting_game
from tucoopy.power import shapley_shubik_index

g = weighted_voting_game([50, 49, 1], quota=51)
print(shapley_shubik_index(g))  # about [0.667, 0.167, 0.167]
```

`tucoopy.power` also contains two values for general TU games: the **solidarity value**
(Nowak-Radzik), which averages marginal contributions inside each coalition, and the
**egalitarian Shapley value** $\alpha\,\mathrm{Sh} + (1-\alpha)\,v(N)/n$.
