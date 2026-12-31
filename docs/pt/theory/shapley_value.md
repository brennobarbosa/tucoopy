# O valor de Shapley

> Quanto vale, em média, a chegada de um jogador?

---

## Definição

Imagine os jogadores entrando em uma sala em ordem aleatória, com todas as $n!$ ordens igualmente prováveis. Cada um recebe o que acrescenta a quem já está lá.

!!! note "Definição"
    O **valor de Shapley** do jogador $i$ é

    $$
    \varphi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{\lvert S\rvert!\,(n-\lvert S\rvert-1)!}{n!}\,\bigl(v(S \cup \{i\}) - v(S)\bigr).
    $$

O peso de $S$ é a probabilidade de que exatamente os membros de $S$ cheguem antes de $i$: há $\lvert S\rvert!$ maneiras de ordenar quem chegou e $(n-\lvert S\rvert-1)!$ de ordenar quem falta.

---

## Fazendo à mão

No [gasoduto](tu_games.md), $v(\{1,2\})=80$, $v(\{1,3\})=60$, $v(\{2,3\})=70$, $v(N)=100$:

| Ordem | Empresa 1 | Empresa 2 | Empresa 3 |
|---|---|---|---|
| 1, 2, 3 | 0 | 80 | 20 |
| 1, 3, 2 | 0 | 40 | 60 |
| 2, 1, 3 | 80 | 0 | 20 |
| 2, 3, 1 | 30 | 0 | 70 |
| 3, 1, 2 | 60 | 40 | 0 |
| 3, 2, 1 | 30 | 70 | 0 |
| **Média** | **33,33** | **38,33** | **28,33** |

Cada linha soma 100, portanto a média também: o valor é eficiente. A empresa 2 lidera porque participa dos dois pares mais valiosos.

```python
from tucoopy import Game
from tucoopy.solutions import shapley_value

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
print([round(xi, 2) for xi in shapley_value(pipeline)])  # [33.33, 38.33, 28.33]
```

---

## A caracterização de Shapley

!!! abstract "Teorema (Shapley, 1953)"
    O valor de Shapley é a única solução pontual, definida em todos os jogos com jogadores $N$, que satisfaz **eficiência**, **simetria**, **jogador nulo** e **aditividade**.

??? note "Demonstração"
    **O valor satisfaz os axiomas.** A eficiência foi vista acima. Um jogador nulo só tem contribuições marginais iguais a zero. Se $i$ e $j$ são simétricos, trocar suas posições em cada ordem leva a contribuição de um na do outro. A aditividade vale porque a fórmula é linear em $v$.

    **Unicidade.** Seja $\sigma$ uma solução com os quatro axiomas. Considere primeiro o jogo $c\,u_T$, em que $u_T$ é o [jogo de unanimidade](transforms.md) e $c \in \mathbb{R}$. Os jogadores fora de $T$ são nulos e recebem 0. Os membros de $T$ são simétricos e recebem o mesmo. Pela eficiência,

    $$
    \sigma_i(c\,u_T) = \begin{cases} c/\lvert T\rvert & i \in T, \\ 0 & i \notin T. \end{cases}
    $$

    Todo jogo se escreve de modo único como $v = \sum_T d(T)\,u_T$. Pela aditividade, $\sigma_i(v) = \sum_{T \ni i} d(T)/\lvert T\rvert$. Os axiomas determinam $\sigma$ por completo e, como $\varphi$ também os satisfaz, $\sigma = \varphi$. $\blacksquare$

A demonstração entrega uma segunda fórmula: cada dividendo $d(T)$ é dividido igualmente entre os membros de $T$.

Nenhum dos quatro axiomas é supérfluo. Retirando um, surge outra solução:

| Sem | Também satisfaz os outros três |
|---|---|
| Eficiência | valor de Banzhaf |
| Simetria | o vetor marginal de uma ordem fixa |
| Jogador nulo | divisão igualitária $v(N)/n$ |
| Aditividade | prenucleolus |

---

## Outros caminhos para o mesmo valor

**Monotonicidade (Young, 1985).** Suponha que as contribuições marginais de $i$ em $v$ sejam todas pelo menos tão grandes quanto em $w$. É razoável exigir que $i$ não receba menos em $v$. O valor de Shapley é a única solução pontual com essa propriedade, eficiência e simetria, sem precisar de aditividade.

**Contribuições equilibradas (Myerson, 1980).** Escreva $v_{-j}$ para o subjogo sem $j$. Para quaisquer $i$ e $j$,

$$
\varphi_i(v) - \varphi_i(v_{-j}) = \varphi_j(v) - \varphi_j(v_{-i}).
$$

O que $i$ perde se $j$ vai embora é igual ao que $j$ perde se $i$ vai embora. Com eficiência, essa igualdade determina o valor.

**Potencial (Hart e Mas-Colell, 1989).** Existe uma única função $P$ dos jogos em números, com $P(\emptyset) = 0$, cujas variações somam exatamente $v(N)$:

$$
\sum_{i \in N} \bigl(P(N,v) - P(N \setminus \{i\}, v)\bigr) = v(N),
\qquad
\varphi_i(v) = P(N,v) - P(N \setminus \{i\}, v).
$$

Em termos dos dividendos, $P(N,v) = \sum_{T} d(T)/\lvert T\rvert$.

---

## Shapley e o núcleo

O valor de Shapley nem sempre pertence ao núcleo, mesmo quando o núcleo existe. No [jogo das luvas](balancedness.md#jogos-de-mercado), o núcleo é $\{(0,0,1)\}$, mas o valor é $(1/6, 1/6, 2/3)$. Ele recompensa os donos de luvas esquerdas porque às vezes a contribuição deles é decisiva, mesmo que a concorrência os deixe sem poder de barganha.

Em [jogos convexos](convex_games.md) o conflito desaparece, e o valor está sempre no núcleo.

---

## Variantes

| Variante | O que muda | Função |
|---|---|---|
| Shapley ponderado | jogadores com pesos diferentes | `weighted_shapley_value` |
| Banzhaf | toda coalizão dos outros pesa igual | `banzhaf_value` |
| Semivalores | o peso depende só do tamanho da coalizão | `semivalue` |
| Owen | jogadores organizados em uniões | `owen_value` |
| Myerson | comunicação limitada por um grafo | `myerson_value` |

O cálculo exato percorre todas as $2^n$ coalizões. Para muitos jogadores, `shapley_value_sample` sorteia ordens e devolve também o erro padrão. Veja [Trabalhando com jogos grandes](../guides/large_games.md).
