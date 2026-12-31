# Dominação e conjuntos estáveis

O [núcleo](stability.md) verifica se alguma coalizão conseguiria mais do que recebe. Von Neumann e Morgenstern, que fundaram a teoria, partiram de uma comparação diferente: dadas duas divisões concretas, há um grupo capaz de trocar uma pela outra?

---

## Dominação

!!! note "Definição"
    Sejam $x$ e $y$ imputações. Dizemos que $y$ **domina** $x$ por meio de uma coalizão $S \ne \emptyset$ se

    $$
    y_i > x_i \ \text{ para todo } i \in S
    \qquad\text{e}\qquad
    y(S) \le v(S).
    $$

    Dizemos simplesmente que $y$ domina $x$ se isso ocorre para alguma coalizão $S$.

A primeira condição diz que todos os membros de $S$ preferem $y$. A segunda, que eles têm força para obter por conta própria o que $y$ lhes promete. Ambas são necessárias, porque um grupo que deseja a mudança, mas não consegue realizá-la, não representa uma ameaça.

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

A dominação não é transitiva e pode até formar ciclos, de modo que nem sempre existe uma divisão "melhor" do que todas as outras. Diante disso, von Neumann e Morgenstern propuseram procurar um **conjunto** de divisões que se sustente como um todo.

!!! note "Definição"
    Um conjunto $V$ de imputações é **estável** se satisfaz:

    - **Estabilidade interna:** nenhum elemento de $V$ domina outro elemento de $V$.
    - **Estabilidade externa:** toda imputação fora de $V$ é dominada por algum elemento de $V$.

Uma boa interpretação é ver $V$ como uma norma social. Os acordos que respeitam a norma não se contestam entre si, e qualquer acordo que a viole pode ser derrubado por um que a respeita.

### Exemplo: três jogadores decidem por maioria

Suponha que cada par e a grande coalizão valham 1 e que cada jogador sozinho valha 0. O núcleo desse jogo é vazio, mas o conjunto

$$
V = \left\{ \left(\tfrac12, \tfrac12, 0\right),\ \left(\tfrac12, 0, \tfrac12\right),\ \left(0, \tfrac12, \tfrac12\right) \right\}
$$

é estável. Ele descreve a norma segundo a qual dois jogadores se juntam e dividem o ganho ao meio.

??? note "Verificação"
    *Interna.* Para dominar, dois jogadores precisam melhorar ao mesmo tempo. Entre dois elementos de $V$, apenas um jogador melhora.

    *Externa.* Seja $x$ uma imputação fora de $V$. Se dois jogadores recebem menos de $1/2$, o elemento de $V$ que dá $1/2$ a ambos domina $x$. Caso contrário, dois jogadores recebem pelo menos $1/2$; como a soma é 1, recebem exatamente $1/2$ cada, e $x \in V$. $\blacksquare$

Esse mesmo jogo tem infinitos outros conjuntos estáveis, como $\{x : x_3 = c\}$ com $0 \le c < 1/2$. Neles, o jogador 3 recebe uma quantia fixa e os outros dois disputam o restante.

---

## Relação com o núcleo

Todo conjunto estável **contém o núcleo**. De fato, um ponto do núcleo não é dominado por nenhum outro e, pela estabilidade externa, não pode ficar de fora. Segue-se que, se o próprio núcleo for estável, ele será o **único** conjunto estável, como ocorre nos [jogos convexos](convex_games.md) (Shapley, 1971).

Em geral, porém, pode haver muitos conjuntos estáveis, e também pode não haver nenhum: Lucas (1968) construiu um jogo de dez jogadores sem conjunto estável. Essa multiplicidade torna o conceito rico para a interpretação, mas difícil de calcular, e por isso a biblioteca não o implementa.
