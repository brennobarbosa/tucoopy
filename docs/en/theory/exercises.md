# Exercises

Try to solve them before opening the solution. Exercises marked ★ ask for a longer proof.

---

## Games and the core

**1.** Three players are worth 0 alone, and each pair is worth 60. For which values $t = v(N)$ is the game superadditive with an empty core?

??? success "Solution"
    Superadditivity requires $t \ge 60 + 0$. By the [Bondareva–Shapley theorem](balancedness.md), the core is non-empty when $\frac12(60+60+60) = 90 \le t$. Answer: $60 \le t < 90$.

**2.** In the [pipeline](tu_games.md), what is the smallest value of $v(N)$ that makes the core non-empty? What is the core in that case?

??? success "Solution"
    The condition is $v(N) \ge \frac12(80+60+70) = 105$. With $v(N)=105$, adding the three pair constraints gives an equality, so all of them hold with equality. Then $x_1 = 105 - 70 = 35$, $x_2 = 105 - 60 = 45$, and $x_3 = 105 - 80 = 25$. The core is the point $(35, 45, 25)$.

**3.** Show that a null player receives 0 in every core allocation.

??? success "Solution"
    Let $i$ be null and $x$ in the core. Then $x_i \ge v(\{i\}) = 0$. Moreover, $x(N \setminus \{i\}) \ge v(N \setminus \{i\}) = v(N) = x(N)$, so $x_i \le 0$.

**4.** Show that $C(v) + C(w) \subseteq C(v+w)$ and give an example in which the inclusion is strict.

??? success "Solution"
    If $x \in C(v)$ and $y \in C(w)$, then $(x+y)(N) = (v+w)(N)$ and $(x+y)(S) \ge v(S) + w(S)$.

    For a strict inclusion, let $v$ be three-player simple majority, with an empty core, and $w$ the game with $w(N) = 1$ and value 0 for every other coalition. The sum $C(v)+C(w)$ is empty. In $v+w$ the pairs are worth 1 and $N$ is worth 2, and $(2/3, 2/3, 2/3)$ is in the core.

---

## Convexity

**5.** Let $v(S) = f(\lvert S\rvert)$ with $f(0) = 0$. When is $v$ convex? What happens if $v(S) = \lvert S\rvert^2$?

??? success "Solution"
    The marginal contribution when joining $S$ is $f(\lvert S\rvert+1) - f(\lvert S\rvert)$. By the [characterization through marginal contributions](game_classes.md#convexity), $v$ is convex if and only if these differences are non-decreasing.

    For $f(k) = k^2$, the difference is $2k+1$, which increases, and the game is convex. By symmetry and efficiency, the Shapley value gives $n^2/n = n$ to each player and, by convexity, lies in the core.

**6.** Describe the core and the Shapley value of the unanimity game $u_T$.

??? success "Solution"
    $u_T$ is a simple game whose veto players are exactly those in $T$. By the [veto theorem](simple_games.md#the-core-is-veto-power), $C(u_T) = \{x \ge 0 : x(T) = 1,\; x_i = 0 \text{ outside } T\}$. The Shapley value is $1/\lvert T\rvert$ for each member of $T$ and 0 for the others: the center of the core.

---

## Voting

**7.** Compute the Shapley–Shubik index of $[5;\, 3, 2, 2, 1]$. Is the core empty?

??? success "Solution"
    Call the players $A, B, C, D$. The minimal winning coalitions are $\{A,B\}$, $\{A,C\}$, and $\{B,C,D\}$.

    - $D$ is the pivot only when joining $\{B,C\}$: $\frac{2!\,1!}{4!} = \frac1{12}$.
    - $B$ is the pivot when joining $\{A\}$, $\{A,D\}$, or $\{C,D\}$, with weight $\frac1{12}$ in each case. Total: $\frac14$. By symmetry, $C$ also has $\frac14$.
    - $A$ gets the rest: $1 - \frac1{12} - \frac12 = \frac5{12}$.

    Nobody belongs to all three minimal coalitions, so there is no veto and the core is empty.

**8.** Show that a simple game is proper and strong if and only if $v = v^*$.

??? success "Solution"
    Since $v^*(S) = 1 - v(N \setminus S)$, the equality $v = v^*$ means $v(S) + v(N \setminus S) = 1$ for every $S$: exactly one of $S$ and $N \setminus S$ wins. "At most one" is the definition of proper, and "at least one" that of strong.

---

## Single-valued solutions

**9.** Two players own one left glove each, and the third owns a right one. A pair of gloves is worth 1. Compute the Shapley value and compare it with the core.

??? success "Solution"
    Player 1 contributes only when arriving right after player 3 and before player 2, that is, in the order $3,1,2$: $\varphi_1 = 1/6$. By symmetry $\varphi_2 = 1/6$, and by efficiency $\varphi_3 = 2/3$.

    The core is $\{(0,0,1)\}$. Indeed, $x_1 + x_3 \ge 1$ forces $x_2 = 0$, and $x_2 + x_3 \ge 1$ forces $x_1 = 0$.

**10.** Check that the [Talmud](nucleolus.md#the-talmud-problem) division $(50, 75, 75)$, with debts 100, 200, and 300, follows the disputed garment rule for every pair.

??? success "Solution"
    - **Creditors 1 and 2** received 125 together. Creditor 1 claims 100 and concedes 25. Creditor 2 claims everything. The disputed 100 is split in half: $(50,\; 25+50) = (50, 75)$.
    - **Creditors 1 and 3** also received 125, and the computation is the same: $(50, 75)$.
    - **Creditors 2 and 3** received 150. Both claim everything, and the division is $(75, 75)$.

**11.** ★ Three planes need runways of cost $c_1 \le c_2 \le c_3$, and $c(S) = \max_{i \in S} c_i$. Show that the Shapley value charges each plane $c_1/3$ for the first stretch, planes 2 and 3 $(c_2 - c_1)/2$ each for the second, and plane 3 $c_3 - c_2$ for the last.

??? success "Solution"
    Write $c = c_1 a + (c_2 - c_1)\, b + (c_3 - c_2)\, d$. In this sum, $a(S) = 1$ if $S \ne \emptyset$, $b(S) = 1$ if $S$ contains 2 or 3, and $d(S) = 1$ if $S$ contains 3. In all other cases the three are 0. The equality follows by looking at the largest index in $S$.

    In $a$ the three players are symmetric, and each gets $1/3$. In $b$ player 1 is null and the other two are symmetric: $(0, \frac12, \frac12)$. In $d$ only player 3 is not null: $(0,0,1)$. Additivity finishes the proof. The same argument works for $n$ planes.

**12.** ★ Show that, in two-player games with $v(N) \ge v(\{1\}) + v(\{2\})$, the Shapley value, the nucleolus, and the only point of the kernel coincide.

??? success "Solution"
    *Shapley.* The average of the two orders is $\varphi_1 = \frac12\bigl[v(\{1\}) + v(N) - v(\{2\})\bigr]$, which is the standard solution.

    *Kernel.* The only coalition containing 1 but not 2 is $\{1\}$, so $s_{12} = v(\{1\}) - x_1$ and $s_{21} = v(\{2\}) - x_2$. If $s_{12} > s_{21}$, the kernel requires $x_2 = v(\{2\})$, that is, $s_{21} = 0$. Then $s_{12} > 0$, contradicting $x_1 \ge v(\{1\})$. The opposite case is the same. So $s_{12} = s_{21}$, which together with efficiency gives the standard solution.

    *Nucleolus.* It belongs to the kernel, which has a single point.

---

## Checking with the library

```python
from tucoopy import Game
from tucoopy.games import airport_game, glove_game, weighted_voting_game
from tucoopy.geometry import Core
from tucoopy.power import shapley_shubik_index
from tucoopy.solutions import shapley_value

rounded = lambda x: [round(xi, 3) for xi in x]

# Exercise 2
g = Game.from_coalitions(n_players=3, values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 105.0})
print({tuple(rounded(x)) for x in Core(g).vertices()})  # {(35.0, 45.0, 25.0)}

# Exercise 7
print(rounded(shapley_shubik_index(weighted_voting_game([3, 2, 2, 1], quota=5))))
# [0.417, 0.25, 0.25, 0.083]

# Exercise 9
print(rounded(shapley_value(glove_game([1, 1, 0], [0, 0, 1]))))  # [0.167, 0.167, 0.667]

# Exercise 11, with costs 1, 2, and 4 (negative values are costs)
print(rounded(shapley_value(airport_game([1, 2, 4]))))  # [-0.333, -0.833, -2.833]
```
