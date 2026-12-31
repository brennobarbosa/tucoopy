# Classes de jogos e propriedades

Muitos teoremas da teoria só valem para certas classes de jogos. Esta página define as principais, mostra como se encaixam e indica o verificador correspondente em `tucoopy.properties`.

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

Dois grupos separados nunca perdem ao se juntar, pois no pior caso continuam fazendo o que já faziam. É essa hipótese que justifica supor que a grande coalizão se forma.

Superaditividade não garante estabilidade. Com três jogadores, pares valendo 60 e $v(N)=80$, o jogo é superaditivo e seu [núcleo é vazio](stability.md).

---

## Convexidade

!!! note "Definição"
    $(N,v)$ é **convexo** se $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ para quaisquer $S, T \subseteq N$.

A definição fica mais clara em termos de contribuições marginais: **quanto maior o grupo, mais vale a chegada de um jogador**.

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

Jogos convexos são os mais bem-comportados da teoria e têm [uma página própria](convex_games.md).

---

## Equivalência estratégica

Trocar a moeda ou dar a cada jogador um valor fixo antecipado não deveria mudar a análise.

!!! note "Definição"
    $(N,v)$ e $(N,w)$ são **estrategicamente equivalentes** se existem $\alpha > 0$ e $b \in \mathbb{R}^N$ tais que

    $$
    w(S) = \alpha\, v(S) + b(S) \quad \text{para todo } S \subseteq N.
    $$

Tomando $\alpha = 1$ e $b_i = -v(\{i\})$, todo jogo é equivalente a um jogo **0-normalizado**, em que cada jogador sozinho vale zero. Superaditividade, convexidade e balanceamento são preservados. Monotonicidade não é: um $b_i$ muito negativo a destrói.

Se um jogo é superaditivo e **não** é essencial, então ele é aditivo: $v(S) = \sum_{i \in S} v(\{i\})$. Não há ganho a dividir, e o conjunto de imputações tem um único ponto.

---

## Como as classes se encaixam

Um jogo é **totalmente balanceado** se todos os seus subjogos têm núcleo não vazio. É **exato** se, para toda coalizão $S$, existe $x$ no núcleo com $x(S) = v(S)$.

$$
\text{convexo} \;\Rightarrow\; \text{exato} \;\Rightarrow\; \text{totalmente balanceado} \;\Rightarrow\;
\begin{cases} \text{balanceado} \\ \text{superaditivo} \end{cases}
$$

??? note "Por que valem essas implicações"
    - **Convexo ⇒ exato.** Em um jogo convexo, o vetor marginal de uma ordem que começa pelos membros de $S$ está no núcleo e paga exatamente $v(S)$ a $S$. Veja [Jogos convexos](convex_games.md).
    - **Exato ⇒ totalmente balanceado.** Dada $S$, tome $x$ no núcleo com $x(S)=v(S)$. A restrição de $x$ a $S$ é eficiente no subjogo e satisfaz $x(T) \ge v(T)$ para $T \subseteq S$.
    - **Totalmente balanceado ⇒ superaditivo.** Sejam $S,T$ disjuntas e $x$ no núcleo do subjogo em $S \cup T$. Então $v(S \cup T) = x(S) + x(T) \ge v(S) + v(T)$.
    - **Totalmente balanceado ⇒ balanceado.** Basta tomar o subjogo em $N$.

Balanceado e superaditivo são independentes entre si:

- Pares valendo 60 e $v(N)=80$: superaditivo, mas não balanceado.
- $v(\{1\})=v(\{2\})=1$, $v(N)=10$ e as demais coalizões valendo 0: balanceado, mas não superaditivo, pois 1 e 2 perdem ao se juntar.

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

A maioria das verificações enumera pares de coalizões e por isso aceita um limite `max_players`.
`balancedness_check` resolve um programa linear e precisa de um backend de LP.
