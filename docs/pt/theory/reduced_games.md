# Jogos reduzidos e consistência

Três sócios fecham um acordo $x$. Um deles recebe sua parte e vai embora. Os dois que ficam olham para a situação que restou e perguntam:

> Se aplicássemos a mesma regra agora, só entre nós, chegaríamos ao mesmo resultado?

Uma solução que sempre responde "sim" é **consistente**. Para formalizar, é preciso dizer que jogo os remanescentes estão jogando.

---

## O jogo reduzido de Davis–Maschler

!!! note "Definição"
    Sejam $x$ uma alocação e $\emptyset \ne S \subseteq N$. O **jogo reduzido** $(S, v_{S,x})$ é dado por $v_{S,x}(\emptyset) = 0$ e

    $$
    v_{S,x}(T) = \begin{cases}
    v(N) - x(N \setminus S) & T = S, \\[1ex]
    \displaystyle\max_{Q \subseteq N \setminus S} \bigl(v(T \cup Q) - x(Q)\bigr) & \emptyset \ne T \subsetneq S.
    \end{cases}
    $$

O grupo $S$ inteiro divide o que sobrou. Uma coalizão menor $T$ pode chamar de volta quaisquer jogadores $Q$ que saíram, desde que lhes pague o que o acordo já dava, e fica com o resto.

!!! note "Definição"
    Uma solução $\sigma$ tem a **propriedade do jogo reduzido** (JR) se, para todo jogo, toda $x \in \sigma(N,v)$ e toda $S \ne \emptyset$, a restrição $x_S$ pertence a $\sigma(S, v_{S,x})$.

---

## O núcleo é consistente

!!! abstract "Teorema (Peleg, 1986)"
    O núcleo satisfaz JR. Além disso, vale a recíproca: se $n \ge 2$, $x$ é eficiente e $x_S$ está no núcleo de $(S, v_{S,x})$ para todo par $S$, então $x$ está no núcleo de $(N,v)$.

??? note "Demonstração"
    **JR.** Seja $x$ no núcleo. $x_S$ é eficiente no jogo reduzido, pois $x(S) = v(N) - x(N \setminus S)$. Para $\emptyset \ne T \subsetneq S$,

    $$
    v_{S,x}(T) - x(T) = \max_{Q \subseteq N \setminus S} \bigl(v(T \cup Q) - x(T \cup Q)\bigr) \le 0.
    $$

    **Recíproca.** Seja $T$ uma coalizão própria não vazia. Escolha $i \in T$ e $j \notin T$, e considere $S = \{i,j\}$. Tomando $Q = T \setminus \{i\}$ na definição,

    $$
    x_i \ge v_{S,x}(\{i\}) \ge v(T) - x(T \setminus \{i\}),
    $$

    isto é, $x(T) \ge v(T)$. $\blacksquare$

A recíproca diz algo prático: para saber se um acordo é estável, basta que **cada par de jogadores** esteja satisfeito em seu jogo reduzido.

---

## Prekernel e prenucleolus

Um jogo de dois jogadores tem uma solução natural, a **solução padrão**: cada um recebe o que garante sozinho, e o excedente é dividido ao meio.

$$
x_i = v(\{i\}) + \tfrac12\bigl(v(\{i,j\}) - v(\{i\}) - v(\{j\})\bigr).
$$

Para um par $S = \{i,j\}$ vale $v_{S,x}(\{i\}) - x_i = s_{ij}(x)$, o excedente usado na definição do [kernel](bargaining_set.md). Portanto, uma alocação eficiente está no **prekernel** exatamente quando cada par divide seu jogo reduzido segundo a solução padrão.

O **prenucleolus** também satisfaz JR. Sobolev (1975) mostrou que, com covariância e anonimato, essa propriedade o determina entre as soluções pontuais.

Vamos conferir no [gasoduto](tu_games.md):

```python
from itertools import combinations

from tucoopy import Game
from tucoopy.solutions import prenucleolus, shapley_value


def reduced_game(game, x, keep):
    """Jogo reduzido de Davis-Maschler nos jogadores `keep`, renumerados a partir de 0."""
    n = game.n_players
    out = [j for j in range(n) if j not in keep]
    subsets = [Q for r in range(len(out) + 1) for Q in combinations(out, r)]
    worth = lambda players: game.value(sum(1 << p for p in players))

    values = {tuple(range(len(keep))): worth(range(n)) - sum(x[j] for j in out)}
    for r in range(1, len(keep)):
        for T in combinations(range(len(keep)), r):
            members = [keep[t] for t in T]
            values[T] = max(worth([*members, *Q]) - sum(x[j] for j in Q) for Q in subsets)
    return Game.from_coalitions(n_players=len(keep), values=values)


pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
rounded = lambda x: [round(xi, 2) for xi in x]

x = prenucleolus(pipeline).x
print(rounded(x))  # [33.33, 43.33, 23.33]
print(rounded(prenucleolus(reduced_game(pipeline, x, [0, 1])).x))  # [33.33, 43.33]

y = shapley_value(pipeline)
print(rounded(y))  # [33.33, 38.33, 28.33]
print(rounded(shapley_value(reduced_game(pipeline, y, [0, 1]))))  # [30.83, 40.83]
```

O prenucleolus se repete. O valor de Shapley, não.

---

## O valor de Shapley também é consistente, com outra redução

Hart e Mas-Colell (1989) definem o jogo reduzido de outra forma. A coalizão $T$ leva consigo **todos** os que saíram e lhes paga o que a própria solução $\sigma$ daria no subjogo que formam:

$$
v^{\sigma}_{S}(T) = v(T \cup S^c) - \sum_{j \in S^c} \sigma_j\bigl(T \cup S^c, v\bigr),
\qquad S^c = N \setminus S.
$$

Com essa redução, o valor de Shapley é consistente. Mais ainda, é a única solução pontual consistente que coincide com a solução padrão em jogos de dois jogadores.

!!! tip "O que comparar"
    Prenucleolus e Shapley concordam em jogos de dois jogadores e são ambos consistentes. A diferença entre eles está em **como os que ficam avaliam suas alternativas**: escolhendo os melhores parceiros a preços já combinados, ou levando todos e refazendo a conta.
