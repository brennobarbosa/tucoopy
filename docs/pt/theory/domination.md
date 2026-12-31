# Dominação e conjuntos estáveis

O [núcleo](stability.md) pergunta se uma coalizão consegue mais do que recebe. Von Neumann e Morgenstern começaram por outra pergunta: entre duas divisões concretas, qual derruba qual?

---

## Dominação

!!! note "Definição"
    Sejam $x$ e $y$ imputações. $y$ **domina** $x$ por meio de $S \ne \emptyset$ se

    $$
    y_i > x_i \ \text{ para todo } i \in S
    \qquad\text{e}\qquad
    y(S) \le v(S).
    $$

    Dizemos que $y$ domina $x$ se isso ocorre para alguma coalizão $S$.

Todos em $S$ preferem $y$, e $S$ tem força para realizar sua parte de $y$. As duas exigências são necessárias: querer sem poder não ameaça ninguém.

!!! abstract "Teorema"
    Toda imputação do núcleo é não dominada. Se, além disso, $v(N) \ge v(S) + \sum_{i \notin S} v(\{i\})$ para toda $S$, como ocorre em jogos superaditivos, então o núcleo é **exatamente** o conjunto das imputações não dominadas.

??? note "Demonstração"
    Se $y$ domina $x$ por meio de $S$, então $x(S) < y(S) \le v(S)$, e $x$ não está no núcleo.

    Para a recíproca, seja $x$ uma imputação fora do núcleo e $S \ne N$ com $v(S) > x(S)$. Divida o ganho igualmente dentro de $S$ e a sobra igualmente fora:

    $$
    y_i = \begin{cases}
    x_i + \dfrac{v(S) - x(S)}{\lvert S\rvert} & i \in S, \\[2ex]
    v(\{i\}) + \dfrac{v(N) - v(S) - \sum_{j \notin S} v(\{j\})}{n - \lvert S\rvert} & i \notin S.
    \end{cases}
    $$

    Então $y(N)=v(N)$, e pela hipótese $y_i \ge v(\{i\})$ para todos. Assim, $y$ é uma imputação com $y(S) = v(S)$ que domina $x$. $\blacksquare$

---

## Conjuntos estáveis

A dominação não é transitiva e pode formar ciclos. Von Neumann e Morgenstern propuseram procurar não uma divisão, mas um **conjunto** de divisões que se sustente como um todo.

!!! note "Definição"
    Um conjunto $V$ de imputações é **estável** se satisfaz:

    - **Estabilidade interna:** nenhum elemento de $V$ domina outro elemento de $V$.
    - **Estabilidade externa:** toda imputação fora de $V$ é dominada por algum elemento de $V$.

Pense em $V$ como uma norma social: acordos dentro da norma não se atacam, e qualquer acordo fora dela é derrubado por um que a respeita.

### Exemplo: três jogadores, decisão por maioria

Cada par e a grande coalizão valem 1, e cada jogador sozinho vale 0. O núcleo é vazio, mas

$$
V = \left\{ \left(\tfrac12, \tfrac12, 0\right),\ \left(\tfrac12, 0, \tfrac12\right),\ \left(0, \tfrac12, \tfrac12\right) \right\}
$$

é estável.

??? note "Verificação"
    *Interna.* Para dominar, dois jogadores precisam melhorar ao mesmo tempo. Entre dois elementos de $V$, apenas um jogador melhora.

    *Externa.* Seja $x$ uma imputação fora de $V$. Se dois jogadores recebem menos de $1/2$, o elemento de $V$ que dá $1/2$ a ambos domina $x$. Caso contrário, dois jogadores recebem pelo menos $1/2$; como a soma é 1, recebem exatamente $1/2$ cada, e $x \in V$. $\blacksquare$

O mesmo jogo tem infinitos outros conjuntos estáveis, por exemplo $\{x : x_3 = c\}$ com $0 \le c < 1/2$. Neles o jogador 3 recebe uma quantia fixa e os outros dois disputam o resto.

---

## Relação com o núcleo

- Todo conjunto estável **contém o núcleo**, pois um ponto não dominado não pode ficar de fora.
- Se o núcleo já é estável, ele é o **único** conjunto estável. É o que ocorre em [jogos convexos](convex_games.md) (Shapley, 1971).
- Pode haver muitos conjuntos estáveis, e pode não haver nenhum: Lucas (1968) construiu um jogo de dez jogadores sem conjunto estável.

Essa multiplicidade torna a noção rica para interpretar e difícil de calcular. A biblioteca não a implementa.
