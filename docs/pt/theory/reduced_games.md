# Jogos reduzidos e consistência

Três sócios fecham um acordo $x$. Um deles recebe sua parte e vai embora, e os outros dois olham para a situação que restou. Se aplicassem a mesma regra de divisão agora, só entre eles, chegariam ao mesmo resultado?

Uma solução para a qual a resposta é sempre "sim" é chamada de **consistente**. Para tornar essa ideia precisa, temos de dizer qual é o jogo que os sócios restantes estão jogando.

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

O grupo $S$ inteiro divide o que sobrou depois que os demais receberam sua parte. Uma coalizão menor $T$, por sua vez, pode cooperar com quaisquer jogadores $Q$ que já saíram, desde que lhes pague o que o acordo previa. O valor de $T$ é o melhor resultado que ela consegue dessa forma.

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

A recíproca tem uma leitura prática: para saber se um acordo é estável, basta verificar se **cada par de jogadores** está satisfeito em seu jogo reduzido.

O desenho abaixo mostra o que o teorema diz com quatro sócios. Cada ponto do tetraedro é uma divisão, e o sólido verde é o núcleo. Davi recebe a sua parte e sai, o que corta o tetraedro. No triângulo que resulta, Ana, Bia e Caio dividem o que sobrou:

<div
  data-drawing="four"
  data-options='{ "controls": false }'
  data-game='{ "v": { "Ana,Bia": 60, "Ana,Caio": 40, "Bia,Caio": 20, "Ana,Davi": 30, "Bia,Davi": 20, "Caio,Davi": 10, "Ana,Bia,Caio": 100, "Ana,Bia,Davi": 90, "Ana,Caio,Davi": 70, "Bia,Caio,Davi": 50, "Ana,Bia,Caio,Davi": 140 } }'
></div>

A parte verde do triângulo é o núcleo do jogo reduzido entre os três. Mova a barra para mudar a parte de Davi: enquanto ela estiver na faixa verde, existe um acordo estável entre os que ficam. Também é possível escolher outro sócio para sair.

---

## Prekernel e prenucleolus

Um jogo de dois jogadores tem uma solução natural, chamada de **solução padrão**. Cada jogador recebe o que garante sozinho, e o ganho da cooperação é dividido ao meio:

$$
x_i = v(\{i\}) + \tfrac12\bigl(v(\{i,j\}) - v(\{i\}) - v(\{j\})\bigr).
$$

Para um par $S = \{i,j\}$, vale $v_{S,x}(\{i\}) - x_i = s_{ij}(x)$, que é o excedente usado na definição do [kernel](bargaining_set.md). Segue-se que uma alocação eficiente está no **prekernel** exatamente quando cada par divide seu jogo reduzido segundo a solução padrão.

O **prenucleolus** também satisfaz a propriedade do jogo reduzido. Sobolev (1975) mostrou que, junto com a covariância e o anonimato, essa propriedade o distingue de todas as outras soluções pontuais.

Podemos conferir isso com as [três empresas que constroem um gasoduto](tu_games.md). Suponha que a empresa 3 receba sua parte e saia, e que as outras duas refaçam a conta entre si:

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

O prenucleolus do jogo reduzido repete os pagamentos originais, enquanto o valor de Shapley os altera.

---

## O valor de Shapley também é consistente, com outra redução

Hart e Mas-Colell (1989) definem o jogo reduzido de outra forma. Em vez de escolher com quem cooperar, a coalizão $T$ leva consigo **todos** os que saíram e lhes paga o que a própria solução $\sigma$ daria no subjogo que formam:

$$
v^{\sigma}_{S}(T) = v(T \cup S^c) - \sum_{j \in S^c} \sigma_j\bigl(T \cup S^c, v\bigr),
\qquad S^c = N \setminus S.
$$

Com essa definição, o valor de Shapley é consistente. Além disso, é a única solução pontual consistente que coincide com a solução padrão nos jogos de dois jogadores.

!!! tip "O que comparar"
    O prenucleolus e o valor de Shapley coincidem nos jogos de dois jogadores, e ambos são consistentes. A diferença está em **como os jogadores que ficam avaliam suas alternativas**. No primeiro caso, eles escolhem os melhores parceiros e lhes pagam o que já estava combinado. No segundo, cooperam com todos e refazem a conta.
