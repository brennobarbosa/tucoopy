# O valor de Shapley

O valor de Shapley é provavelmente a resposta mais conhecida para a pergunta de como dividir um resultado de forma justa. A ideia é pagar a cada jogador o que ele contribui, em média, para os grupos aos quais se junta.

---

## Definição

Imagine que os jogadores entrem em uma sala, um de cada vez, em ordem aleatória, e que todas as $n!$ ordens sejam igualmente prováveis. Ao entrar, cada um recebe o valor que acrescenta ao grupo que já está lá. O valor de Shapley é o pagamento médio de cada jogador nesse processo.

!!! note "Definição"
    O **valor de Shapley** do jogador $i$ é

    $$
    \varphi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{\lvert S\rvert!\,(n-\lvert S\rvert-1)!}{n!}\,\bigl(v(S \cup \{i\}) - v(S)\bigr).
    $$

O peso de cada coalizão $S$ é a probabilidade de que exatamente os seus membros cheguem antes de $i$. De fato, há $\lvert S\rvert!$ maneiras de ordenar os que chegaram antes e $(n-\lvert S\rvert-1)!$ maneiras de ordenar os que chegam depois.

---

## Fazendo à mão

Voltemos às [três empresas que querem construir um gasoduto](tu_games.md). Os valores dos grupos são $v(\{1,2\})=80$, $v(\{1,3\})=60$, $v(\{2,3\})=70$ e $v(N)=100$. A tabela mostra quanto cada empresa acrescenta em cada uma das seis ordens de chegada possíveis:

| Ordem | Empresa 1 | Empresa 2 | Empresa 3 |
|---|---|---|---|
| 1, 2, 3 | 0 | 80 | 20 |
| 1, 3, 2 | 0 | 40 | 60 |
| 2, 1, 3 | 80 | 0 | 20 |
| 2, 3, 1 | 30 | 0 | 70 |
| 3, 1, 2 | 60 | 40 | 0 |
| 3, 2, 1 | 30 | 70 | 0 |
| **Média** | **33,33** | **38,33** | **28,33** |

Como cada linha soma 100, a média também soma 100, e o valor é eficiente. A empresa 2 recebe a maior parte porque participa dos dois pares mais valiosos.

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

A ordem aleatória é uma boa história, mas a justificativa mais forte para o valor de Shapley é axiomática.

!!! abstract "Teorema (Shapley, 1953)"
    O valor de Shapley é a única solução pontual, definida em todos os jogos com jogadores $N$, que satisfaz **eficiência**, **simetria**, **jogador nulo** e **aditividade**.

??? note "Demonstração"
    **O valor satisfaz os axiomas.** A eficiência foi vista acima. Um jogador nulo só tem contribuições marginais iguais a zero. Se $i$ e $j$ são simétricos, trocar suas posições em cada ordem leva a contribuição de um na do outro. A aditividade vale porque a fórmula é linear em $v$.

    **Unicidade.** Seja $\sigma$ uma solução com os quatro axiomas. Considere primeiro o jogo $c\,u_T$, em que $u_T$ é o [jogo de unanimidade](transforms.md) e $c \in \mathbb{R}$. Os jogadores fora de $T$ são nulos e recebem 0. Os membros de $T$ são simétricos e recebem o mesmo. Pela eficiência,

    $$
    \sigma_i(c\,u_T) = \begin{cases} c/\lvert T\rvert & i \in T, \\ 0 & i \notin T. \end{cases}
    $$

    Todo jogo se escreve de modo único como $v = \sum_T d(T)\,u_T$. Pela aditividade, $\sigma_i(v) = \sum_{T \ni i} d(T)/\lvert T\rvert$. Os axiomas determinam $\sigma$ por completo e, como $\varphi$ também os satisfaz, $\sigma = \varphi$. $\blacksquare$

A demonstração revela também uma segunda fórmula para o valor: cada dividendo $d(T)$ é dividido igualmente entre os membros de $T$.

Nenhum dos quatro axiomas é supérfluo. Se retirarmos qualquer um deles, passa a existir outra solução que satisfaz os outros três:

| Sem | Também satisfaz os outros três |
|---|---|
| Eficiência | valor de Banzhaf |
| Simetria | o vetor marginal de uma ordem fixa |
| Jogador nulo | divisão igualitária $v(N)/n$ |
| Aditividade | prenucleolus |

---

## Outros caminhos para o mesmo valor

Desde o artigo original, foram encontradas várias caracterizações que não usam a aditividade. É notável que ideias tão diferentes levem à mesma solução.

**Monotonicidade (Young, 1985).** Suponha que todas as contribuições marginais de $i$ sejam, em $v$, pelo menos tão grandes quanto em $w$. É razoável exigir que $i$ não receba menos em $v$ do que em $w$. O valor de Shapley é a única solução pontual que satisfaz essa exigência junto com a eficiência e a simetria.

**Contribuições equilibradas (Myerson, 1980).** Escreva $v_{-j}$ para o subjogo sem o jogador $j$. Para quaisquer $i$ e $j$, o valor de Shapley satisfaz

$$
\varphi_i(v) - \varphi_i(v_{-j}) = \varphi_j(v) - \varphi_j(v_{-i}).
$$

Em palavras, o que $i$ perde quando $j$ vai embora é igual ao que $j$ perde quando $i$ vai embora. Junto com a eficiência, essa igualdade determina o valor.

**Potencial (Hart e Mas-Colell, 1989).** Existe uma única função $P$, que associa um número a cada jogo e satisfaz $P(\emptyset) = 0$, cujas variações somam exatamente $v(N)$. O valor de Shapley de cada jogador é a variação causada por sua saída:

$$
\sum_{i \in N} \bigl(P(N,v) - P(N \setminus \{i\}, v)\bigr) = v(N),
\qquad
\varphi_i(v) = P(N,v) - P(N \setminus \{i\}, v).
$$

Em termos dos dividendos, $P(N,v) = \sum_{T} d(T)/\lvert T\rvert$.

---

## Shapley e o núcleo

O valor de Shapley pode ficar fora do núcleo, mesmo quando o núcleo é não vazio. No [jogo das luvas](balancedness.md#jogos-de-mercado), por exemplo, dois jogadores têm uma luva esquerda, um terceiro tem a única direita, e só um par completo tem valor. O núcleo é $\{(0,0,1)\}$, mas o valor de Shapley é $(1/6, 1/6, 2/3)$. Ele recompensa os donos de luvas esquerdas porque, em algumas ordens de chegada, a contribuição deles é decisiva, ainda que a concorrência entre os dois lhes tire o poder de barganha.

Nos [jogos convexos](convex_games.md) esse conflito desaparece, e o valor de Shapley sempre pertence ao núcleo.

---

## Variantes

| Variante | O que muda | Função |
|---|---|---|
| Shapley ponderado | jogadores com pesos diferentes | `weighted_shapley_value` |
| Banzhaf | toda coalizão dos outros pesa igual | `banzhaf_value` |
| Semivalores | o peso depende só do tamanho da coalizão | `semivalue` |
| Owen | jogadores organizados em uniões | `owen_value` |
| Myerson | comunicação limitada por um grafo | `myerson_value` |

O cálculo exato percorre todas as $2^n$ coalizões. Quando há muitos jogadores, a função `shapley_value_sample` estima o valor sorteando ordens de chegada e devolve também o erro padrão da estimativa. Veja [Trabalhando com jogos grandes](../guides/large_games.md).
