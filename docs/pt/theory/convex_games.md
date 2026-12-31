# Jogos convexos

Em um jogo **convexo**, a contribuição de um jogador é tanto maior quanto maior é o grupo ao qual ele se junta. A cooperação funciona como uma bola de neve, e isso traz consequências muito favoráveis: o núcleo nunca é vazio, o valor de Shapley pertence a ele e vários conceitos de solução passam a coincidir. A definição formal e sua versão em termos de contribuições marginais estão em [Classes de jogos](game_classes.md#convexidade).

---

## Vetores marginais

!!! note "Definição"
    Seja $\pi = (i_1, \dots, i_n)$ uma ordem dos jogadores. O **vetor marginal** $x^\pi$ paga a cada jogador o que ele acrescenta ao chegar nessa ordem:

    $$
    x^\pi_{i_k} = v(\{i_1, \dots, i_k\}) - v(\{i_1, \dots, i_{k-1}\}).
    $$

    O **conjunto de Weber** é o fecho convexo dos $n!$ vetores marginais.

Todo vetor marginal é eficiente, e a média de todos eles é o [valor de Shapley](shapley_value.md).

!!! abstract "Teorema (Shapley, 1971; Ichiishi, 1981)"
    São equivalentes:

    1. $(N,v)$ é convexo.
    2. Todo vetor marginal pertence ao núcleo.
    3. O núcleo é igual ao conjunto de Weber.

??? note "Demonstração"
    **(1 ⇒ 2)** Fixe $\pi$ e uma coalizão $S = \{j_1, \dots, j_m\}$, listada na ordem em que seus membros aparecem em $\pi$. Quando $j_k$ chega, já estão presentes pelo menos $j_1, \dots, j_{k-1}$. Pela convexidade,

    $$
    x^\pi_{j_k} \ge v(\{j_1, \dots, j_k\}) - v(\{j_1, \dots, j_{k-1}\}).
    $$

    Somando em $k$, os termos se cancelam e $x^\pi(S) \ge v(S)$.

    **(2 ⇒ 1)** Dadas $S$ e $T$, tome uma ordem que comece por $S \cap T$, continue com $S \setminus T$, depois $T \setminus S$ e por fim os demais. Para $x = x^\pi$ temos $x(S \cap T) = v(S \cap T)$, $x(S) = v(S)$ e $x(S \cup T) = v(S \cup T)$. Como $x$ está no núcleo,

    $$
    v(T) \le x(T) = x(S \cup T) + x(S \cap T) - x(S) = v(S \cup T) + v(S \cap T) - v(S).
    $$

    **(2 ⇔ 3)** O núcleo é convexo. Se contém os vetores marginais, contém o conjunto de Weber. A inclusão contrária, núcleo contido em Weber, vale para **todo** jogo (Weber, 1988). Que (3) implica (2) é imediato. $\blacksquare$

---

## O que se ganha com a convexidade

O teorema tem várias consequências, e outros resultados clássicos reforçam a ideia de que os jogos convexos são os mais bem-comportados da teoria:

- O núcleo é não vazio, e seus vértices são exatamente os vetores marginais.
- O valor de Shapley pertence ao núcleo, de modo que não é preciso escolher entre a justiça de um e a estabilidade do outro.
- O núcleo é o único [conjunto estável](domination.md) (Shapley, 1971).
- O [conjunto de barganha](bargaining_set.md) coincide com o núcleo, e o kernel se reduz ao nucleolus (Maschler, Peleg e Shapley, 1971).
- Todo subjogo também é convexo.

---

## O núcleo e os vetores marginais na figura

Considere o jogo em que $v(\{1,2\})=60$, $v(\{1,3\})=40$, $v(\{2,3\})=20$ e $v(N)=100$, com valor 0 para os jogadores sozinhos.

<div
  class="tucoopjs-figure"
  data-tucoopjs-demo="simplex"
  data-tucoopjs-height="600"
  data-tucoopjs-player='{
  "enableBlockingRegionOverlay": true
  }'
  data-tucoopjs-draw='{
  "showCore": true
  }'
  data-tucoopjs-spec='{
    "schema_version": "0.2.0",
    "game": {
      "n_players": 3,
      "player_labels": ["P1", "P2", "P3"],
      "characteristic_function": [
        { "coalition_mask": 1, "value": 0 },
        { "coalition_mask": 2, "value": 0 },
        { "coalition_mask": 4, "value": 0 },
        { "coalition_mask": 3, "value": 60 },
        { "coalition_mask": 5, "value": 40 },
        { "coalition_mask": 6, "value": 20 },
        { "coalition_mask": 7, "value": 100 }
      ]
    },
    "series": []
  }'
></div>
<div class="tucoopjs-caption">
  Demo (tucoopjs): em um jogo convexo, os vértices do núcleo são os vetores marginais.
</div>

O código a seguir confirma que o jogo é convexo, que os vértices do núcleo são os vetores marginais e que o valor de Shapley pertence ao núcleo:

```python
from tucoopy import Game
from tucoopy.geometry import Core, weber_marginal_vectors
from tucoopy.properties import is_convex
from tucoopy.solutions import shapley_value

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)
as_set = lambda points: {tuple(round(xi, 6) + 0.0 for xi in x) for x in points}

print(is_convex(g))  # True
print(as_set(Core(g).vertices()) == as_set(weber_marginal_vectors(g)))  # True
print(Core(g).contains(shapley_value(g)))  # True
```

---

## Onde aparecem

Os jogos convexos surgem naturalmente em alguns problemas conhecidos de divisão.

**Falências.** Um patrimônio $E$ não é suficiente para pagar as dívidas $d_1, \dots, d_n$. Definimos o valor de um grupo $S$ de credores como o que sobra depois que todos os outros são pagos integralmente:

$$
v(S) = \max\{0,\; E - d(N \setminus S)\}.
$$

Esse jogo é convexo. Ele reaparece na página do [nucleolus](nucleolus.md#o-problema-do-talmude), onde ajuda a resolver um problema antigo do Talmude.

**Aeroportos.** Aviões maiores exigem pistas mais longas, e o custo de atender um grupo $S$ é o da maior pista necessária: $c(S) = \max_{i \in S} c_i$. Essa função de custo é côncava, portanto o jogo $v = -c$ é convexo. O valor de Shapley tem aqui uma leitura simples, pois o custo de cada trecho da pista é dividido igualmente entre os aviões que o utilizam (Littlechild e Owen, 1973).

```python
from tucoopy.games import airport_game, bankruptcy_game

print(is_convex(bankruptcy_game(200, [100, 200, 300])))  # True

airport = airport_game([1, 2, 4])  # os valores são custos com sinal negativo
print(is_convex(airport), [round(-xi, 3) for xi in shapley_value(airport)])
# True [0.333, 0.833, 2.833]
```

Nesse exemplo, o primeiro trecho custa 1 e é dividido entre os três aviões. O segundo também custa 1, mas é usado apenas pelos dois aviões maiores. O último, de custo 2, é pago inteiramente pelo maior.
