# An introduction to cooperative game theory

**Game theory** studies situations where our outcomes depend not only on our own decisions, but also on the choices of others.

This happens all the time: in negotiations, markets, collaborative projects, shared infrastructure, political coalitions -- and even in the everyday choice between cooperating or acting alone.

In cooperative game theory, however, the focus shifts.

Instead of asking:

> *"What move should I make now?"*

we ask a different question. Simpler. And often more practical:

> **What do we gain by cooperating -- and how should we split that gain?**

Imagine a group of agents who can form alliances. Alone, each agent can generate some value. Together, they can often generate much more.

But the truly interesting point is not just that cooperation creates value.

It is that **different groups create different amounts of value**.

Some coalitions are strong. Others are weak. Certain participants are decisive in some combinations and almost irrelevant in others.

Cooperative game theory exists precisely to describe and analyze this structure of cooperation.

Here, we do not focus on step-by-step decisions or individual strategies. We assume something else: that participants can make binding agreements[^1].

[^1]: An agreement is *binding* when there is no room for bluffing. If agents make an agreement, it is not possible for any of them to fail to carry it out.

The central object is no longer strategy, but the **value structure of coalitions** -- that is, how much each possible group can generate when it cooperates.

From there, we begin to ask questions such as:

- Who is essential for cooperation to work?
- Which agreements are stable, in the sense that no group has an incentive to leave them?
- What does a "fair" split mean in practice?
- To what extent does the outcome depend on bargaining power or voting rules?

Different questions lead to different solution concepts.

Some prioritize **fairness** and **symmetry**.
Others emphasize **stability** and **resistance to deviations**.
Others still capture **influence** or **power** within the group.

None of them is universally "correct". Each reflects a particular way of looking at cooperation.

An example helps make this concrete.

Imagine that building a gas pipeline could benefit several interested companies. Building it is too expensive for a single company. But when several companies join forces, the project becomes viable.

Different groups of companies can make the project viable in different ways and therefore generate different construction costs (or different net benefits).

So a natural question arises:

> How should we reasonably split the cost -- or the benefit -- of that cooperation?

Cooperative game theory provides the tools to describe situations like this and to compare different ways of sharing the value created when agents decide to cooperate.

---

## How to read this part

The first pages build **intuition**. The later ones read like a textbook: definition, theorem, proof, and a numerical example. Proofs are collapsed, and you can follow the text without opening them.

| Question | Pages |
|---|---|
| How do we describe cooperation? | [TU games](tu_games.md), [Allocations](allocations.md), [Notation](notation.md) |
| What kinds of games are there? | [Game properties](game_classes.md), [Convex games](convex_games.md), [Transforms](transforms.md) |
| Which agreements resist deviations? | [Stability and the core](stability.md), [Bondareva–Shapley](balancedness.md), [Domination](domination.md), [ε-core](set_solutions.md) |
| What about threats and answers? | [Bargaining set and kernel](bargaining_set.md), [Nucleolus](nucleolus.md), [Modiclus](modiclus.md) |
| What is a fair division? | [Solutions and axioms](axioms.md), [Shapley value](shapley_value.md), [Reduced games](reduced_games.md) |
| What if some values are missing? | [Incomplete games](incomplete_games.md) |
| Who is in charge in a vote? | [Simple games](simple_games.md), [Power indices](power.md) |

To compare everything on one page, see the [overview of solutions](solution_concepts.md). To practice, try the [solved exercises](exercises.md).

Several examples use the same gas pipeline with three companies, so you can see how each concept answers the same situation:

| Solution | Company 1 | Company 2 | Company 3 |
|---|---|---|---|
| Shapley value | 33.33 | 38.33 | 28.33 |
| Nucleolus | 33.33 | 43.33 | 23.33 |
| Modiclus | 36.67 | 36.67 | 26.67 |
| Myerson, without the 1–3 link | 23.33 | 58.33 | 18.33 |

If, by the end, you can look at an allocation and say which principles it respects and which it sacrifices, you will have grasped the essence of cooperative game theory.

The development closely follows the organization of Peleg and Sudhölter, *Introduction to the Theory of Cooperative Games*. See the [references](../project/references.md).
