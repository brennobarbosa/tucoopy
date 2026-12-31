# Classes de jogos e propriedades

Muitos resultados da teoria valem apenas para certas classes de jogos. Esta página apresenta as principais, explica como elas se relacionam e indica a função de `tucoopy.properties` que verifica cada propriedade.

| Propriedade | Condição | Função |
|---|---|---|
| Monótono | $S \subseteq T \Rightarrow v(S) \le v(T)$ | `is_monotone` |
| Superaditivo | $v(S \cup T) \ge v(S) + v(T)$ para $S, T$ disjuntas | `is_superadditive` |
| Convexo | $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ | `is_convex` |
| Essencial | $v(N) > \sum_i v(\{i\})$ | `is_essential` |
| Balanceado | o núcleo é não vazio | `balancedness_check` |
| Simples | $v(S) \in \{0, 1\}$ | `is_simple_game` |

---

## Superaditividade

!!! note "Definição"
    $(N,v)$ é **superaditivo** se $v(S \cup T) \ge v(S) + v(T)$ sempre que $S \cap T = \emptyset$.

Em um jogo superaditivo, dois grupos separados nunca perdem ao se juntar. Essa hipótese é natural em muitas situações, porque, no pior dos casos, os dois grupos podem continuar fazendo o que já faziam. É ela também que justifica supor que a grande coalizão se forma.

A superaditividade não garante, porém, que o acordo seja estável. Um jogo com três jogadores em que os pares valem 60 e $v(N)=80$ é superaditivo, e ainda assim seu [núcleo é vazio](stability.md).

---

## Convexidade

!!! note "Definição"
    $(N,v)$ é **convexo** se $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ para quaisquer $S, T \subseteq N$.

A definição fica mais clara em termos de contribuições marginais: em um jogo convexo, **quanto maior é o grupo, mais ele ganha com a chegada de um jogador**.

!!! abstract "Proposição"
    $(N,v)$ é convexo se, e somente se, para todo jogador $i$ e todas as coalizões $S \subseteq T \subseteq N \setminus \{i\}$,

    $$
    v(S \cup \{i\}) - v(S) \;\le\; v(T \cup \{i\}) - v(T).
    $$

??? note "Demonstração"
    ($\Rightarrow$) Aplique a definição às coalizões $S \cup \{i\}$ e $T$. A união é $T \cup \{i\}$ e a interseção é $S$, logo $v(T \cup \{i\}) + v(S) \ge v(S \cup \{i\}) + v(T)$.

    ($\Leftarrow$) Sejam $S, T$ quaisquer e $S \setminus T = \{i_1, \dots, i_k\}$. Acrescente esses jogadores, um a um, a $S \cap T$ e a $T$. Em cada passo, a contribuição de $i_j$ ao grupo que partiu de $T$ é pelo menos a contribuição ao grupo que partiu de $S \cap T$, porque o segundo está contido no primeiro. Somando os $k$ passos,

    $$
    v(S \cup T) - v(T) \;\ge\; v(S) - v(S \cap T). \qquad \blacksquare
    $$

Os jogos convexos são os mais bem-comportados da teoria e têm [uma página própria](convex_games.md).

---

## Equivalência estratégica

Medir os valores em outra moeda ou entregar a cada jogador uma quantia fixa antes da negociação não deveria alterar a análise de um jogo. A noção de equivalência estratégica formaliza essa ideia.

!!! note "Definição"
    $(N,v)$ e $(N,w)$ são **estrategicamente equivalentes** se existem $\alpha > 0$ e $b \in \mathbb{R}^N$ tais que

    $$
    w(S) = \alpha\, v(S) + b(S) \quad \text{para todo } S \subseteq N.
    $$

Tomando $\alpha = 1$ e $b_i = -v(\{i\})$, vemos que todo jogo é equivalente a um jogo **0-normalizado**, em que cada jogador sozinho vale zero. Essa transformação preserva a superaditividade, a convexidade e o balanceamento. A monotonicidade, por outro lado, pode se perder, pois basta que algum $b_i$ seja suficientemente negativo.

Vale notar ainda que um jogo superaditivo que **não** é essencial é necessariamente aditivo, ou seja, $v(S) = \sum_{i \in S} v(\{i\})$. Nesse caso a cooperação não traz nenhum ganho a ser dividido, e o conjunto de imputações tem um único ponto.

---

## Como as classes se encaixam

Precisamos de mais duas definições. Um jogo é **totalmente balanceado** se todos os seus subjogos têm núcleo não vazio, e é **exato** se, para toda coalizão $S$, existe $x$ no núcleo com $x(S) = v(S)$. As classes se relacionam da seguinte forma:

$$
\text{convexo} \;\Rightarrow\; \text{exato} \;\Rightarrow\; \text{totalmente balanceado} \;\Rightarrow\;
\begin{cases} \text{balanceado} \\ \text{superaditivo} \end{cases}
$$

??? note "Por que valem essas implicações"
    - **Convexo ⇒ exato.** Em um jogo convexo, o vetor marginal de uma ordem que começa pelos membros de $S$ está no núcleo e paga exatamente $v(S)$ a $S$. Veja [Jogos convexos](convex_games.md).
    - **Exato ⇒ totalmente balanceado.** Dada $S$, tome $x$ no núcleo com $x(S)=v(S)$. A restrição de $x$ a $S$ é eficiente no subjogo e satisfaz $x(T) \ge v(T)$ para $T \subseteq S$.
    - **Totalmente balanceado ⇒ superaditivo.** Sejam $S,T$ disjuntas e $x$ no núcleo do subjogo em $S \cup T$. Então $v(S \cup T) = x(S) + x(T) \ge v(S) + v(T)$.
    - **Totalmente balanceado ⇒ balanceado.** Basta tomar o subjogo em $N$.

As duas propriedades no fim da cadeia, porém, são independentes entre si. O jogo em que os pares valem 60 e $v(N)=80$ é superaditivo, mas não é balanceado. Já o jogo em que $v(\{1\})=v(\{2\})=1$, $v(N)=10$ e as demais coalizões valem 0 é balanceado, mas não é superaditivo, pois os jogadores 1 e 2 perdem ao se juntar.

O código abaixo classifica esses jogos e mais dois:

```python
from tucoopy import Game
from tucoopy.properties import balancedness_check, is_convex, is_superadditive

pairs = {(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0}
games = {
    "total 80": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 80.0}),
    "total 100": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 100.0}),
    "total 120": Game.from_coalitions(n_players=3, values={**pairs, (0, 1, 2): 120.0}),
    "singles": Game.from_coalitions(n_players=3, values={(0,): 1.0, (1,): 1.0, (0, 1, 2): 10.0}),
}
for name, g in games.items():
    print(name, is_superadditive(g), balancedness_check(g).core_nonempty, is_convex(g))
# total 80 True False False
# total 100 True True False
# total 120 True True True
# singles False True False
```

A maioria das verificações percorre pares de coalizões e, por isso, aceita um limite de jogadores no parâmetro `max_players`. A função `balancedness_check` é diferente: ela resolve um programa linear e precisa de um [backend de PL](../guides/lp_backends.md).
