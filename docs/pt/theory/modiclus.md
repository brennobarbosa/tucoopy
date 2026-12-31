# O modiclus

O [nucleolus](nucleolus.md) ouve apenas um tipo de queixa: "sozinhos, conseguiríamos mais". Mas uma coalizão também tem força pelo que pode **impedir**. O modiclus, ou *nucleolus modificado*, introduzido por Peter Sudhölter, leva as duas coisas em conta.

---

## O que o nucleolus não vê

Volte ao jogo das luvas: os jogadores 1 e 2 têm uma luva esquerda cada, o jogador 3 tem a única direita, e um par vale 1. O nucleolus é $(0, 0, 1)$.

Ele ignora que os jogadores 1 e 2, juntos, têm um poder enorme. Sozinhos produzem $v(\{1,2\}) = 0$, mas sem eles o jogador 3 também não produz nada. No [jogo dual](transforms.md#o-jogo-dual), que mede o que se pode impedir, $v^*(\{1,2\}) = 1$.

---

## Definição

Seja $e(S,x) = v(S) - x(S)$ o excesso de $S$. Para cada par ordenado de coalizões $(S,T)$, a diferença

$$
e(S,x) - e(T,x)
$$

mede quanto $S$ está mais insatisfeita que $T$: é a **inveja** de $S$ em relação a $T$.

!!! note "Definição"
    O **modiclus** é a alocação eficiente $x$ para a qual a lista das diferenças $e(S,x) - e(T,x)$, sobre todos os pares de coalizões e em ordem decrescente, é lexicograficamente mínima.

O nucleolus reduz a maior reclamação. O modiclus reduz primeiro a maior **desigualdade** entre reclamações.

!!! abstract "Teorema"
    O modiclus existe e é único em todo jogo.

??? note "Demonstração"
    **Existência.** Tomando $T = \emptyset$, a maior diferença é pelo menos $e(S,x)$ para toda $S$. Limitá-la por uma constante obriga $x_i \ge v(\{i\}) - c$ para todo $i$ e, com a eficiência, limita $x$ a um conjunto compacto. Nele vale o mesmo argumento usado para o [nucleolus](nucleolus.md#definicao).

    **Unicidade.** As diferenças são funções afins de $x$. O argumento do ponto médio mostra que, em dois minimizadores $x$ e $y$, todas as diferenças coincidem. Tomando $T = \emptyset$, vem $e(S,x) = e(S,y)$ para toda $S$, e portanto $x = y$. $\blacksquare$

---

## A leitura pelo jogo dual

Se $x$ é eficiente, o excesso no jogo dual é o oposto do excesso do complemento:

$$
v^*(S) - x(S) = -\,e(N \setminus S,\, x).
$$

Então $e(S,x) - e(T,x)$ é a soma de um excesso em $v$, o de $S$, com um excesso em $v^*$, o de $N \setminus T$. O modiclus trata igualmente o que as coalizões **conseguem** e o que podem **impedir**.

!!! abstract "Proposição"
    O modiclus é **autodual**: o de $v$ é igual ao de $v^*$.

??? note "Demonstração"
    Passar de $v$ para $v^*$ troca $e(S,x)$ por $-e(N \setminus S, x)$. A diferença associada a $(S,T)$ passa a ser $e(N \setminus T, x) - e(N \setminus S, x)$, que já estava na lista, associada ao par $(N \setminus T, N \setminus S)$. A lista ordenada é a mesma. $\blacksquare$

Há também uma construção que o reduz ao prenucleolus. Duplique os jogadores: cada $i$ ganha uma cópia $i^*$. No conjunto $N \cup N^*$, defina a **cobertura dual**

$$
\tilde v(S \cup T^*) = \max\{\, v(S) + v^*(T),\; v^*(S) + v(T) \,\}.
$$

!!! abstract "Teorema (Sudhölter, 1997)"
    O modiclus de $v$ é a restrição a $N$ do prenucleolus de $\tilde v$.

---

## Fazendo à mão

No jogo das luvas, os jogadores 1 e 2 são simétricos. Pela unicidade recebem o mesmo, e $x = (a, a, 1-2a)$.

A maior diferença é o maior excesso menos o menor. Para $0 \le a \le \frac12$:

- O maior excesso é $e(\{1,3\},x) = a$.
- O menor é o mais negativo entre $e(\{1,2\},x) = -2a$ e $e(\{3\},x) = -(1-2a)$.

A maior diferença é, portanto,

$$
a + \max\{2a,\; 1-2a\} =
\begin{cases} 1 - a & a \le \frac14, \\ 3a & a \ge \frac14. \end{cases}
$$

O mínimo está em $a = \frac14$. O modiclus é $(\frac14, \frac14, \frac12)$: cada **lado do mercado** recebe metade.

| Solução | Jogador 1 | Jogador 2 | Jogador 3 |
|---|---|---|---|
| Nucleolus | 0 | 0 | 1 |
| Valor de Shapley | 1/6 | 1/6 | 2/3 |
| Modiclus | 1/4 | 1/4 | 1/2 |

O nucleolus supõe que os donos de luvas esquerdas competem. O modiclus considera que eles podem se unir. O preço dessa visão é a estabilidade: aqui o núcleo é $\{(0,0,1)\}$, e o modiclus está fora dele.

```python
from tucoopy import Game
from tucoopy.solutions import modiclus, nucleolus

gloves = Game.from_value_function(
    n_players=3, value_fn=lambda S: float(2 in S and len(S) >= 2)
)
rounded = lambda x: [round(xi, 4) + 0.0 for xi in x]

result = modiclus(gloves)
print(rounded(nucleolus(gloves).x), rounded(result.x))  # [0.0, 0.0, 1.0] [0.25, 0.25, 0.5]
print(round(result.levels[0], 4))  # 0.75
```

A biblioteca precisa do valor de **todas** as $2^n$ coalizões. `Game.from_value_function` já preenche todas; com `from_coalitions`, informe também os zeros.

---

## Pesos que representam a votação

Uma votação ponderada pode ser descrita por muitos pesos diferentes. Existe uma escolha canônica?

Se o jogo é próprio e forte, Peleg (1968) mostrou que o nucleolus serve como vetor de pesos. Fora desse caso, ele pode falhar.

!!! abstract "Teorema (Sudhölter, 1996)"
    Em toda votação ponderada, o modiclus é um vetor de pesos que representa o jogo: com uma cota adequada, as coalizões vencedoras são exatamente as mesmas.

Em $[5;\, 3, 2, 2, 1]$, o nucleolus dá zero ao jogador 4 e iguala os outros três. Com esses pesos, $\{2,3\}$, que perde, pesa tanto quanto $\{1,2\}$, que vence. O modiclus recupera os pesos originais:

```python
def separates(game, x):
    """Toda coalizão vencedora pesa mais que toda perdedora?"""
    n = game.n_players
    weight = lambda S: sum(x[i] for i in range(n) if S >> i & 1)
    win = [weight(S) for S in range(1 << n) if game.value(S) == 1]
    lose = [weight(S) for S in range(1 << n) if game.value(S) == 0]
    return min(win) > max(lose) + 1e-9


w = [3, 2, 2, 1]
vote = Game.from_value_function(
    n_players=4, value_fn=lambda S: float(sum(w[i] for i in S) >= 5)
)
for x in (nucleolus(vote).x, modiclus(vote).x):
    print(rounded(x), separates(vote, x))
# [0.3333, 0.3333, 0.3333, 0.0] False
# [0.375, 0.25, 0.25, 0.125] True
```

---

## Propriedades

- É eficiente, covariante, trata jogadores simétricos igualmente e dá 0 a jogadores nulos.
- É individualmente racional em jogos superaditivos.
- Em [jogos convexos](convex_games.md), pertence ao núcleo (Sudhölter, 1997).
- Em jogos de **soma constante**, em que $v(S) + v(N \setminus S) = v(N)$, temos $v = v^*$, e ele coincide com o prenucleolus.
- **Não** é aditivo e, em geral, não pertence ao núcleo nem satisfaz a [propriedade do jogo reduzido](reduced_games.md) de Davis e Maschler.

!!! tip "Quando usar"
    Prefira o **nucleolus** quando a preocupação é evitar que grupos saiam do acordo. Prefira o **modiclus** quando o poder de bloquear também deve contar, como em votações e em mercados com dois lados organizados.

O cálculo compara todos os pares de coalizões e fica caro depressa. Veja os tempos em [Otimizando a performance](../guides/performance.md).
