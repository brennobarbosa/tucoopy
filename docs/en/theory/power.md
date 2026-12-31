# Power in simple games

In a vote, having many votes is not the same as having much power. A power index measures how often a player **changes the outcome**.

!!! note "Definition"
    Player $i$ is **critical** in a winning coalition $S \ni i$ if $S \setminus \{i\}$ is losing.

---

## The two classic indices

**Shapley–Shubik** imagines the players arriving in random order. In each order, exactly one player is the **pivot**: the one whose arrival turns a losing coalition into a winning one. The index is the share of the $n!$ orders in which $i$ is the pivot:

$$
\varphi_i = \sum_{\substack{S \ni i \\ i \text{ critical in } S}} \frac{(\lvert S\rvert-1)!\,(n-\lvert S\rvert)!}{n!}.
$$

It is the Shapley value applied to a simple game.

**Banzhaf** imagines each of the others voting for or against with equal probability, independently. If $\eta_i$ is the number of coalitions in which $i$ is critical,

$$
\beta_i = \frac{\eta_i}{2^{n-1}},
\qquad
\bar\beta_i = \frac{\eta_i}{\sum_j \eta_j}.
$$

The first is the probability that $i$ is decisive. The second is normalized to add up to 1.

!!! example "By hand: $[51;\, 50, 49, 1]$"
    The winning coalitions are $\{1,2\}$, $\{1,3\}$, and $\{1,2,3\}$. Player 1 is critical in all three, player 2 only in $\{1,2\}$, and player 3 only in $\{1,3\}$.

    - Normalized Banzhaf: $(3, 1, 1)/5 = (0.6,\; 0.2,\; 0.2)$.
    - Shapley–Shubik: player 2 is the pivot only in the order $1,2,3$, and player 3 only in $1,3,2$. Result: $(4, 1, 1)/6$.

    The player with 49 votes has the same power as the player with 1 vote.

In the drawing, the players arrive in each of the six orders, and the pivot of each order scores 1:

<div
  data-drawing="shapley"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 1, "13": 1, "123": 1}}'
  data-options='{"controls": false}'
></div>

---

## Two real cases

**EEC Council of Ministers (1958).** France, Germany, and Italy had 4 votes each, Belgium and the Netherlands 2, Luxembourg 1, and the quota was 12. Without Luxembourg, every sum of votes is even. Luxembourg's vote never turns 11 into 12, and its power was **zero**.

**UN Security Council.** There are 15 members, 5 of them permanent with a veto, and a resolution needs 9 votes in favor. Ignoring abstentions, the game is equivalent to $[39;\, 7,7,7,7,7,1,\dots,1]$. By the Shapley–Shubik index, the five permanent members hold about 98% of the power.

```python
from tucoopy.games import weighted_voting_game
from tucoopy.power import (
    banzhaf_index,
    shapley_shubik_index,
    shapley_shubik_index_weighted_voting,
)

eec = weighted_voting_game([4, 4, 4, 2, 2, 1], quota=12)
print([round(p, 3) for p in shapley_shubik_index(eec)])
# [0.233, 0.233, 0.233, 0.15, 0.15, 0.0]
print([round(p, 3) for p in banzhaf_index(eec)])
# [0.238, 0.238, 0.238, 0.143, 0.143, 0.0]

un = shapley_shubik_index_weighted_voting([7] * 5 + [1] * 10, quota=39)
print(round(un[0], 4), round(un[-1], 4))  # 0.1963 0.0019
```

!!! tip "The paradox of new members"
    In 1973, the EEC moved to $[41;\, 10,10,10,10,5,5,3,3,2]$. Luxembourg's share of the votes fell from $1/17$ to $2/58$, but its Shapley–Shubik index rose from 0 to about 0.0095. Adding members and diluting votes can **increase** someone's power.

---

## Other ways of counting

| Index | What it counts |
|---|---|
| Shapley–Shubik | orders in which $i$ turns a losing coalition into a winning one |
| Banzhaf | coalitions in which $i$ is critical |
| Coleman | critical coalitions relative to winning (prevent) or losing (initiate) ones |
| Johnston | critical coalitions, shared among all their critical players |
| Deegan–Packel | minimal winning coalitions, shared equally among members |
| Holler (public good) | minimal winning coalitions containing $i$ |
| Rae | coalitions whose outcome agrees with $i$'s vote |
| Koenig–Brauninger | share of winning coalitions that contain $i$ |

Indices may rank players differently, and in some of them even a null player gets a positive value. In the 1958 EEC, Luxembourg's Rae index is 0.5: someone who influences nothing still agrees with the outcome half the time. **Agreeing with the outcome is not having power over it.**

### Which one to choose?

- **Shapley–Shubik** when there is a prize to share among the winners.
- **Banzhaf** when you care about the chance of influencing the decision, with no prize to share.
- **Coleman** when blocking and passing are different powers to measure.
- **Deegan–Packel** and **Holler** when only minimal coalitions are expected to form.

---

## Why these indices and not others?

The sum of two simple games is usually not a simple game, so the additivity used in the [characterization of Shapley](shapley_value.md) no longer makes sense. Dubey (1975) replaced it with the **transfer** axiom:

$$
\sigma(v \vee w) + \sigma(v \wedge w) = \sigma(v) + \sigma(w),
$$

where a coalition wins in $v \vee w$ if it wins in at least one of the games, and in $v \wedge w$ if it wins in both. On monotone simple games, transfer, efficiency, symmetry, and the null player axiom determine the Shapley–Shubik index.

---

## Two values for general TU games

`tucoopy.power` also contains the **solidarity value** (Nowak–Radzik), which averages marginal contributions inside each coalition, and the **egalitarian Shapley value** $\alpha\,\mathrm{Sh} + (1-\alpha)\,v(N)/n$. Both can give a null player a positive value, on purpose.
