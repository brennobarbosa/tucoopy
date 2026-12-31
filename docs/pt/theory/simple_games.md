# Jogos simples e votação ponderada

Em uma votação, só importa saber se um grupo consegue ou não aprovar uma proposta. Os **jogos simples** descrevem essa situação com apenas dois valores, 0 e 1.

!!! note "Definição"
    Um **jogo simples** satisfaz $v(S) \in \{0,1\}$ para toda coalizão $S$. Se $v(S)=1$, $S$ é **vencedora**; se $v(S)=0$, é **perdedora**.

Nesta página supomos também que o jogo é **monótono**, ou seja, que acrescentar membros a uma coalizão vencedora nunca a torna perdedora, e que $v(N)=1$. A biblioteca é menos exigente: para calcular os [índices de poder](power.md), ela verifica apenas se todos os valores são 0 ou 1.

---

## Coalizões vencedoras minimais

Uma coalizão vencedora é **minimal** quando perde se qualquer um de seus membros sair. Em um jogo monótono, conhecer as coalizões vencedoras minimais é conhecer o jogo inteiro, pois uma coalizão vence se, e somente se, contém alguma delas. Outros termos usados com frequência são:

| Termo | Significado |
|---|---|
| Próprio | se $S$ vence, $N \setminus S$ perde |
| Forte | se $S$ perde, $N \setminus S$ vence |
| Jogador com **veto** | pertence a toda coalizão vencedora |
| **Ditador** | $\{i\}$ vence, e toda coalizão vencedora contém $i$ |
| Jogador **nulo** | não pertence a nenhuma coalizão vencedora minimal |

Um jogo próprio nunca aprova duas propostas contraditórias ao mesmo tempo, porque dois grupos separados não podem vencer. Em um jogo forte não há impasse, pois sempre que um grupo perde o complementar vence.

---

## Votação ponderada

!!! note "Definição"
    Dados pesos $w_i \ge 0$ e uma cota $q > 0$, o jogo $[q;\, w_1, \dots, w_n]$ tem

    $$
    v(S) = 1 \iff \sum_{i \in S} w_i \ge q.
    $$

Os pesos são apenas uma forma de representar o jogo, e a mesma votação pode ter várias representações. Por exemplo, $[51;\, 50, 49, 1]$ e $[3;\, 2, 1, 1]$ são o **mesmo jogo**, com coalizões vencedoras minimais $\{1,2\}$ e $\{1,3\}$. O jogador 1 tem veto, e o jogador com 49 votos tem exatamente a mesma importância que o jogador com 1 voto.

### Nem todo jogo simples é ponderado

Considere quatro jogadores e suponha que as coalizões vencedoras minimais sejam $\{1,2\}$ e $\{3,4\}$. Se esse jogo pudesse ser descrito por pesos e uma cota, teríamos

$$
w_1 + w_2 \ge q, \quad w_3 + w_4 \ge q
\quad\Rightarrow\quad
w_1 + w_2 + w_3 + w_4 \ge 2q.
$$

Por outro lado, $\{1,3\}$ e $\{2,4\}$ são perdedoras, e isso obriga a mesma soma a ser menor que $2q$. A contradição mostra que não existem tais pesos.

O argumento pode ser generalizado. Em uma votação ponderada, se partirmos de uma lista de coalizões vencedoras e trocarmos jogadores entre elas, nunca chegaremos a uma lista em que todas são perdedoras. Taylor e Zwicker (1992) mostraram que essa condição caracteriza os jogos ponderados.

```python
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.properties import find_integer_weighted_voting_representation, is_weighted_voting_game

g = weighted_voting_game([50, 49, 1], quota=51)
print(find_integer_weighted_voting_representation(g))  # ([2, 1, 1], 3)

blocks = Game.from_value_function(
    n_players=4, value_fn=lambda S: float({0, 1} <= set(S) or {2, 3} <= set(S))
)
print(is_weighted_voting_game(blocks))  # False
```

A função procura uma representação com pesos inteiros até o limite `max_weight`. Um resultado negativo significa, portanto, que não há representação dentro desse limite. No exemplo acima, sabemos pelo argumento anterior que não há nenhuma.

---

## O núcleo e o poder de veto

!!! abstract "Teorema"
    Seja $V$ o conjunto dos jogadores com veto em um jogo simples com $v(N)=1$. O núcleo é não vazio se, e somente se, $V \ne \emptyset$. Nesse caso,

    $$
    C(v) = \{x \in \mathbb{R}^n : x \ge 0,\; x(V) = 1,\; x_i = 0 \text{ para } i \notin V\}.
    $$

??? note "Demonstração"
    Seja $x$ no núcleo. Como $v(\{i\}) \ge 0$, temos $x \ge 0$. Se $i$ não tem veto, existe uma coalizão vencedora $S$ sem $i$, e $1 = x(N) \ge x(S) + x_i \ge 1 + x_i$. Logo $x_i = 0$. Se ninguém tivesse veto, teríamos $x = 0$, o que contradiz $x(N) = 1$.

    Reciprocamente, seja $x$ do conjunto indicado. Toda coalizão vencedora contém $V$, portanto $x(S) \ge x(V) = 1 = v(S)$. As perdedoras exigem apenas $x(S) \ge 0$. $\blacksquare$

Em uma decisão por maioria simples entre três jogadores, ninguém tem veto. O núcleo é, portanto, vazio, e qualquer acordo pode ser desfeito por uma nova maioria.

O teorema mostra também o limite do núcleo na análise de votações: ele identifica quem tem veto, mas não distingue graus de influência entre os demais. Os [índices de poder](power.md) foram criados para isso.
