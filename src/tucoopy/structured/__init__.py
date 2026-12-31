"""
# Games with structure.

A game with 40 players has about one trillion coalitions, but it may be described by 40 numbers.
The functions of this package work on those numbers and never go through the coalitions, so they can
handle games with hundreds of players.

- Airport game: the cost of each player.
- Bankruptcy game: the claims and the estate.
- Tree game: the network that links the players to a source, and the cost of each section.
- Any game written as a list of rules, such as "if A and B are in, and C is not, add 5".

For weighted voting, see
[`shapley_shubik_index_weighted_voting`][tucoopy.power.shapley_shubik.shapley_shubik_index_weighted_voting] and
[`banzhaf_index_weighted_voting`][tucoopy.power.banzhaf.banzhaf_index_weighted_voting].
"""

from __future__ import annotations

from .airport import airport_nucleolus, airport_shapley
from .bankruptcy import bankruptcy_nucleolus, bankruptcy_shapley
from .rules import Rule, rules_game, rules_shapley
from .tree import tree_game, tree_nucleolus, tree_shapley

__all__ = [
    "airport_shapley",
    "airport_nucleolus",
    "bankruptcy_shapley",
    "bankruptcy_nucleolus",
    "Rule",
    "rules_game",
    "rules_shapley",
    "tree_game",
    "tree_nucleolus",
    "tree_shapley",
]
