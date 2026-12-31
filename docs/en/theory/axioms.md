# Solutions and axioms

There are many ways to divide $v(N)$. Instead of defending a formula, we can turn the question around:

> What properties should a good division have, and which rules satisfy them?

This is the **axiomatic method**. It turns a debate about formulas into a debate about principles.

---

## What a solution is

!!! note "Definition"
    Let $\Gamma$ be a class of games. A **solution** on $\Gamma$ is a rule $\sigma$ that assigns to each game $(N,v) \in \Gamma$ a set of feasible allocations:

    $$
    \sigma(N,v) \subseteq \{x \in \mathbb{R}^n : x(N) \le v(N)\}.
    $$

    If the set always has exactly one element, the solution is **single-valued**, and we treat $\sigma(N,v)$ as a vector.

The core is a solution that may be empty. The Shapley value and the prenucleolus are single-valued. The Banzhaf value falls outside this definition, since it may distribute more than $v(N)$, but the axioms below still apply to it.

---

## Axioms

Players $i$ and $j$ are **symmetric** if $v(S \cup \{i\}) = v(S \cup \{j\})$ for every $S$ containing neither of them. Player $i$ is **null** if $v(S \cup \{i\}) = v(S)$ for every $S$.

| Axiom | Requirement |
|---|---|
| **Efficiency** (EFF) | $x(N) = v(N)$ |
| **Individual rationality** (IR) | $x_i \ge v(\{i\})$ |
| **Symmetry** (SYM) | symmetric players receive the same |
| **Null player** (NP) | null players receive 0 |
| **Covariance** (COV) | $\sigma(\alpha v + b) = \alpha\,\sigma(v) + b$ for $\alpha > 0$ |
| **Additivity** (ADD) | $\sigma(v + w) = \sigma(v) + \sigma(w)$ |
| **Reduced game property** (RGP) | if some players leave with what they received, those who stay do not want to redo the division |

They are not all of the same kind:

- **EFF** and **IR** say that the agreement is feasible and voluntary.
- **SYM** and **NP** are principles of fairness: treat equals equally, and do not pay those who add nothing.
- **COV** says that the solution does not depend on the currency or the zero point used to measure.
- **ADD** is the most technical and the most debatable. Dividing two projects together or separately gives the same result, which rules out any interaction between them in the negotiation.
- **RGP** is a consistency principle, explained in [Reduced games](reduced_games.md).

---

## Who satisfies what

| Solution | Exists | EFF | IR | SYM | NP | COV | ADD | RGP |
|---|---|---|---|---|---|---|---|---|
| Shapley value | always | ✓ | superadditive | ✓ | ✓ | ✓ | ✓ | – |
| Banzhaf value | always | – | superadditive | ✓ | ✓ | ✓ | ✓ | – |
| Prenucleolus | always | ✓ | superadditive | ✓ | ✓ | ✓ | – | ✓ |
| Nucleolus | if there are imputations | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |
| Modiclus | always | ✓ | superadditive | ✓ | ✓ | ✓ | – | – |
| Tau value | quasi-balanced | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |

"Superadditive" means that the property holds on that class but may fail outside it. RGP refers to the Davis–Maschler reduced game.

The **core**, which is a set, satisfies EFF, IR, NP, COV, and RGP, and treats players anonymously. Instead of additive, it is **superadditive**: $C(v) + C(w) \subseteq C(v+w)$.

---

## Characterizations

A list of axioms **characterizes** a solution when it is the only one satisfying all of them. Compare these three:

!!! abstract "Shapley (1953)"
    The Shapley value is the only single-valued solution with EFF, SYM, NP, and ADD. [Proof](shapley_value.md#shapleys-characterization).

!!! abstract "Sobolev (1975)"
    The prenucleolus is the only single-valued solution with COV, anonymity, and RGP, when games may have any finite number of players drawn from an infinite universe.

!!! abstract "Peleg (1986)"
    On games with a non-empty core, and with at least three potential players, the core is the only non-empty solution with IR, superadditivity, and RGP.

The theorems reveal the underlying choice. Shapley and the prenucleolus are both efficient, symmetric, and covariant. What separates them is **additivity** on one side and **consistency** on the other. Choosing a solution is, in the end, choosing between principles.
