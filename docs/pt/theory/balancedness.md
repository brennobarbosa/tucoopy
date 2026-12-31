# O teorema de Bondareva–Shapley

[Vimos](stability.md) que o núcleo pode ser vazio. Existe um teste que decida isso olhando apenas para $v$, sem procurar uma alocação? Bondareva (1963) e Shapley (1967) responderam, de forma independente, que sim.

---

## A ideia: dividir o tempo entre coalizões

No [exemplo do gasoduto](tu_games.md), $v(\{1,2\})=80$, $v(\{1,3\})=60$, $v(\{2,3\})=70$ e $v(N)=100$.

Imagine que cada empresa tenha uma unidade de tempo e dedique metade dele a cada um dos dois pares de que participa. Cada par funciona então por meio período, e a produção total é

$$
\tfrac12 \cdot 80 + \tfrac12 \cdot 60 + \tfrac12 \cdot 70 = 105 > 100.
$$

Trabalhar em pares renderia mais do que a grande coalizão. Nenhuma divisão de 100 pode satisfazer todos os pares, e o núcleo é vazio.

---

## Coleções balanceadas

!!! note "Definição"
    Uma coleção $\mathcal{B}$ de coalizões não vazias é **balanceada** se existem pesos $\lambda_S > 0$, para $S \in \mathcal{B}$, tais que

    $$
    \sum_{S \in \mathcal{B},\; S \ni i} \lambda_S = 1 \quad \text{para todo } i \in N.
    $$

Os pesos são as frações de tempo, e a condição diz que cada jogador usa exatamente todo o seu tempo. Toda partição de $N$ é balanceada, com pesos iguais a 1. Nesse sentido, coleções balanceadas são partições generalizadas.

!!! abstract "Teorema (Bondareva–Shapley)"
    O núcleo de $(N,v)$ é não vazio se, e somente se, para toda coleção balanceada $\mathcal{B}$ com pesos $(\lambda_S)$,

    $$
    \sum_{S \in \mathcal{B}} \lambda_S\, v(S) \le v(N).
    $$

??? note "Demonstração"
    **Necessidade.** Seja $x$ no núcleo. Então

    $$
    \sum_{S \in \mathcal{B}} \lambda_S v(S) \le \sum_{S \in \mathcal{B}} \lambda_S x(S)
    = \sum_{i \in N} x_i \sum_{S \ni i} \lambda_S = x(N) = v(N).
    $$

    **Suficiência.** Considere o programa linear que procura o menor total capaz de satisfazer todas as coalizões:

    $$
    m = \min\; x(N) \quad \text{sujeito a} \quad x(S) \ge v(S) \ \text{ para todo } S \ne \emptyset.
    $$

    Ele é viável (tome $x$ com coordenadas grandes) e limitado (a restrição de $N$ dá $x(N) \ge v(N)$). Pela dualidade forte,

    $$
    m = \max\; \sum_{S \ne \emptyset} \lambda_S v(S) \quad \text{sujeito a} \quad \sum_{S \ni i} \lambda_S = 1 \ \forall i, \quad \lambda \ge 0.
    $$

    As coalizões com $\lambda_S > 0$ em uma solução dual formam uma coleção balanceada, e a hipótese dá $m \le v(N)$. Como também $m \ge v(N)$, vale a igualdade. Uma solução ótima do primeiro problema é, portanto, eficiente e satisfaz todas as coalizões: está no núcleo. $\blacksquare$

---

## Basta testar as coleções minimais

Uma coleção balanceada é **minimal** se nenhuma subcoleção própria é balanceada. Seus pesos são únicos e correspondem aos vértices do problema dual, portanto basta testar essas coleções. Com três jogadores são seis:

| Coleção | Pesos | Condição |
|---|---|---|
| $\{N\}$ | $1$ | trivial |
| $\{1\}, \{2\}, \{3\}$ | $1, 1, 1$ | $v(1)+v(2)+v(3) \le v(N)$ |
| $\{i\}, \{j,k\}$ (três casos) | $1, 1$ | $v(i) + v(jk) \le v(N)$ |
| $\{1,2\}, \{1,3\}, \{2,3\}$ | $\tfrac12, \tfrac12, \tfrac12$ | $v(12)+v(13)+v(23) \le 2v(N)$ |

Em um jogo superaditivo, apenas a última condição pode falhar. Com quatro jogadores já são 42 coleções, e o número cresce muito depressa. Na prática, resolve-se o programa linear:

```python
from tucoopy import Game
from tucoopy.properties import balancedness_check

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
result = balancedness_check(pipeline)
print(result.core_nonempty, round(result.objective, 6))  # False 105.0
print({bin(S): round(w, 6) for S, w in result.weights.items()})
# {'0b11': 0.5, '0b101': 0.5, '0b110': 0.5}
```

`weights` é o **certificado**: a combinação de coalizões que torna o acordo impossível. Cada chave é uma máscara de bits, e `0b11` representa os jogadores 0 e 1. O valor 105 também diz quanto a grande coalizão precisaria valer para que o núcleo deixasse de ser vazio.

---

## Jogos de mercado

Suponha que cada agente possua uma dotação de bens e uma função de utilidade côncava e contínua, medida em dinheiro. O valor de $S$ é o máximo que seus membros obtêm redistribuindo entre si as próprias dotações. O resultado é um **jogo de mercado**.

!!! abstract "Teorema (Shapley–Shubik, 1969)"
    Um jogo é de mercado se, e somente se, é totalmente balanceado, isto é, se todos os seus subjogos têm núcleo não vazio.

Em particular, mercados com utilidades côncavas sempre têm núcleo não vazio. O mesmo vale para jogos de atribuição, em que compradores e vendedores formam pares (Shapley e Shubik, 1971). Exemplo mínimo: dois jogadores têm uma luva esquerda cada, e um terceiro tem a única luva direita.

```python
from tucoopy.games import glove_game
from tucoopy.geometry import Core

gloves = glove_game([1, 1, 0], [0, 0, 1])
print([[round(xi, 6) + 0.0 for xi in x] for x in Core(gloves).vertices()])  # [[0.0, 0.0, 1.0]]
```

O núcleo dá tudo a quem tem o bem escasso. É estável, porque os donos de luvas esquerdas concorrem entre si até o preço cair a zero. Se é justo, é outra pergunta: o [valor de Shapley](shapley_value.md) do mesmo jogo é $(1/6, 1/6, 2/3)$.
