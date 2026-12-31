# Jogos simples e votação ponderada

Em uma votação, o que importa é se um grupo consegue ou não aprovar uma proposta. Um **jogo simples** registra exatamente isso.

!!! note "Definição"
    Um **jogo simples** satisfaz $v(S) \in \{0,1\}$ para toda coalizão $S$. Se $v(S)=1$, $S$ é **vencedora**; se $v(S)=0$, é **perdedora**.

Nesta página supomos também que o jogo é **monótono** (acrescentar membros não transforma vitória em derrota) e que $v(N)=1$. A biblioteca exige apenas os valores 0 e 1 antes de calcular [índices de poder](power.md).

---

## Coalizões vencedoras minimais

Uma coalizão vencedora é **minimal** se perde ao retirar qualquer membro. Em um jogo monótono, a lista das minimais descreve tudo: uma coalizão vence se, e somente se, contém alguma delas.

| Termo | Significado |
|---|---|
| Próprio | se $S$ vence, $N \setminus S$ perde |
| Forte | se $S$ perde, $N \setminus S$ vence |
| Jogador com **veto** | pertence a toda coalizão vencedora |
| **Ditador** | $\{i\}$ vence, e toda coalizão vencedora contém $i$ |
| Jogador **nulo** | não pertence a nenhuma coalizão vencedora minimal |

Um jogo próprio nunca aprova duas propostas contraditórias. Um jogo forte nunca trava.

---

## Votação ponderada

!!! note "Definição"
    Dados pesos $w_i \ge 0$ e uma cota $q > 0$, o jogo $[q;\, w_1, \dots, w_n]$ tem

    $$
    v(S) = 1 \iff \sum_{i \in S} w_i \ge q.
    $$

Os pesos são só uma representação. $[51;\, 50, 49, 1]$ e $[3;\, 2, 1, 1]$ são o **mesmo jogo**, com coalizões vencedoras minimais $\{1,2\}$ e $\{1,3\}$. O jogador 1 tem veto, e o de 49 votos vale tanto quanto o de 1 voto.

### Nem todo jogo simples é ponderado

Com quatro jogadores, sejam $\{1,2\}$ e $\{3,4\}$ as coalizões vencedoras minimais. Se houvesse pesos e cota,

$$
w_1 + w_2 \ge q, \quad w_3 + w_4 \ge q
\quad\Rightarrow\quad
w_1 + w_2 + w_3 + w_4 \ge 2q.
$$

Mas $\{1,3\}$ e $\{2,4\}$ perdem, o que obriga a mesma soma a ser menor que $2q$. Contradição.

A ideia é geral. Partindo de uma lista de coalizões vencedoras, trocar jogadores entre elas nunca pode deixar todas perdedoras. Taylor e Zwicker (1992) mostraram que essa condição caracteriza os jogos ponderados.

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

A busca é limitada por `max_weight`. Um resultado negativo significa que não há representação com pesos inteiros até esse limite; no exemplo acima, o argumento prova que não há nenhuma.

---

## O núcleo é o poder de veto

!!! abstract "Teorema"
    Seja $V$ o conjunto dos jogadores com veto em um jogo simples com $v(N)=1$. O núcleo é não vazio se, e somente se, $V \ne \emptyset$. Nesse caso,

    $$
    C(v) = \{x \in \mathbb{R}^n : x \ge 0,\; x(V) = 1,\; x_i = 0 \text{ para } i \notin V\}.
    $$

??? note "Demonstração"
    Seja $x$ no núcleo. Como $v(\{i\}) \ge 0$, temos $x \ge 0$. Se $i$ não tem veto, existe uma coalizão vencedora $S$ sem $i$, e $1 = x(N) \ge x(S) + x_i \ge 1 + x_i$. Logo $x_i = 0$. Se ninguém tivesse veto, teríamos $x = 0$, o que contradiz $x(N) = 1$.

    Reciprocamente, seja $x$ do conjunto indicado. Toda coalizão vencedora contém $V$, portanto $x(S) \ge x(V) = 1 = v(S)$. As perdedoras exigem apenas $x(S) \ge 0$. $\blacksquare$

Na maioria simples com três jogadores ninguém tem veto, e o núcleo é vazio: qualquer acordo pode ser desfeito por uma nova maioria. O teorema também mostra o limite do núcleo aqui. Ele enxerga veto, mas não distingue graus de influência. Para isso existem os [índices de poder](power.md).
