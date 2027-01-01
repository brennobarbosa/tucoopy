# O modiclus

O [nucleolus](nucleolus.md) considera apenas um tipo de reclamação, a do grupo que conseguiria mais por conta própria. Mas uma coalizão também tem força pelo que é capaz de **impedir** os outros de fazer. O modiclus, ou *nucleolus modificado*, foi introduzido por Peter Sudhölter para levar em conta esses dois tipos de poder.

---

## O que o nucleolus não vê

Considere o [jogo das luvas](balancedness.md#jogos-de-mercado): os jogadores 1 e 2 têm uma luva esquerda cada um, o jogador 3 tem a única luva direita, e só um par completo tem valor, igual a 1. O nucleolus desse jogo é $(0, 0, 1)$.

Essa resposta ignora um fato importante. Juntos, os jogadores 1 e 2 não produzem nada, pois $v(\{1,2\}) = 0$, mas sem eles o jogador 3 também não produz. Se agirem em bloco, têm portanto um grande poder de negociação. Esse poder aparece no [jogo dual](transforms.md#o-jogo-dual), que mede o que cada coalizão pode impedir, e no qual $v^*(\{1,2\}) = 1$.

---

## Definição

Seja $e(S,x) = v(S) - x(S)$ o excesso de $S$. Para cada par ordenado de coalizões $(S,T)$, a diferença

$$
e(S,x) - e(T,x)
$$

mede quanto a insatisfação de $S$ supera a de $T$. Podemos interpretá-la como a **inveja** que $S$ sente de $T$.

!!! note "Definição"
    O **modiclus** é a alocação eficiente $x$ para a qual a lista das diferenças $e(S,x) - e(T,x)$, sobre todos os pares de coalizões e em ordem decrescente, é lexicograficamente mínima.

O nucleolus procura reduzir a maior reclamação. O modiclus procura reduzir, em primeiro lugar, a maior **desigualdade** entre reclamações.

!!! abstract "Teorema"
    O modiclus existe e é único em todo jogo.

??? note "Demonstração"
    **Existência.** Tomando $T = \emptyset$, a maior diferença é pelo menos $e(S,x)$ para toda $S$. Limitá-la por uma constante obriga $x_i \ge v(\{i\}) - c$ para todo $i$ e, com a eficiência, limita $x$ a um conjunto compacto. Nele vale o mesmo argumento usado para o [nucleolus](nucleolus.md#definicao).

    **Unicidade.** As diferenças são funções afins de $x$. O argumento do ponto médio mostra que, em dois minimizadores $x$ e $y$, todas as diferenças coincidem. Tomando $T = \emptyset$, vem $e(S,x) = e(S,y)$ para toda $S$, e portanto $x = y$. $\blacksquare$

---

## A leitura pelo jogo dual

Quando $x$ é eficiente, o excesso de uma coalizão no jogo dual é o oposto do excesso de seu complemento no jogo original:

$$
v^*(S) - x(S) = -\,e(N \setminus S,\, x).
$$

Em consequência, $e(S,x) - e(T,x)$ é a soma do excesso de $S$ em $v$ com o excesso de $N \setminus T$ em $v^*$. É nesse sentido que o modiclus dá o mesmo peso ao que as coalizões **conseguem** e ao que podem **impedir**.

!!! abstract "Proposição"
    O modiclus é **autodual**: o de $v$ é igual ao de $v^*$.

??? note "Demonstração"
    Passar de $v$ para $v^*$ troca $e(S,x)$ por $-e(N \setminus S, x)$. A diferença associada a $(S,T)$ passa a ser $e(N \setminus T, x) - e(N \setminus S, x)$, que já estava na lista, associada ao par $(N \setminus T, N \setminus S)$. A lista ordenada é a mesma. $\blacksquare$

Existe também uma construção que reduz o modiclus ao prenucleolus de um jogo maior. Nela, cada jogador $i$ ganha uma cópia $i^*$ e, no conjunto $N \cup N^*$, define-se a **cobertura dual**

$$
\tilde v(S \cup T^*) = \max\{\, v(S) + v^*(T),\; v^*(S) + v(T) \,\}.
$$

!!! abstract "Teorema (Sudhölter, 1997)"
    O modiclus de $v$ é a restrição a $N$ do prenucleolus de $\tilde v$.

---

## Fazendo à mão

Vamos calcular o modiclus do jogo das luvas. Os jogadores 1 e 2 têm exatamente o mesmo papel, ou seja, são simétricos. Como o modiclus é único, eles recebem o mesmo valor, e podemos escrever $x = (a, a, 1-2a)$.

A maior diferença entre excessos é o maior excesso menos o menor. Para $0 \le a \le \frac12$, o maior excesso é $e(\{1,3\},x) = a$. O menor é o mais negativo entre $e(\{1,2\},x) = -2a$ e $e(\{3\},x) = -(1-2a)$. A maior diferença é, portanto,

$$
a + \max\{2a,\; 1-2a\} =
\begin{cases} 1 - a & a \le \frac14, \\ 3a & a \ge \frac14. \end{cases}
$$

Essa expressão atinge o mínimo em $a = \frac14$, e o modiclus é $(\frac14, \frac14, \frac12)$. Cada **lado do mercado** fica com metade do valor.

O desenho chega ao mesmo resultado sem usar a simetria. Ele diminui a maior diferença permitida entre os excessos de duas coalizões, até sobrar uma única divisão:

<div
  data-drawing="modiclus"
  data-python-game="gloves"
  data-game='{"players": ["1", "2", "3"], "v": {"13": 1, "23": 1, "123": 1}}'
></div>

| Solução | Jogador 1 | Jogador 2 | Jogador 3 |
|---|---|---|---|
| Nucleolus | 0 | 0 | 1 |
| Valor de Shapley | 1/6 | 1/6 | 2/3 |
| Modiclus | 1/4 | 1/4 | 1/2 |

A comparação mostra a diferença entre os dois conceitos. O nucleolus supõe que os donos de luvas esquerdas competem entre si, enquanto o modiclus considera que eles podem se unir. O preço dessa visão é a estabilidade: aqui o núcleo é $\{(0,0,1)\}$, e o modiclus não pertence a ele.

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

O cálculo exige o valor de **todas** as $2^n$ coalizões. `Game.from_value_function` já preenche a tabela inteira, mas, se você usar `from_coalitions`, precisa informar também as coalizões que valem zero.

---

## Pesos que representam a votação

Uma mesma votação ponderada pode ser descrita por muitos vetores de pesos diferentes, e é natural perguntar se algum deles é especial. Peleg (1968) mostrou que, quando o jogo é próprio e forte, o próprio nucleolus serve como vetor de pesos. Fora desse caso, ele pode falhar, mas o modiclus sempre funciona:

!!! abstract "Teorema (Sudhölter, 1996)"
    Em toda votação ponderada, o modiclus é um vetor de pesos que representa o jogo: com uma cota adequada, as coalizões vencedoras são exatamente as mesmas.

Na votação $[5;\, 3, 2, 2, 1]$, por exemplo, o nucleolus dá zero ao jogador 4 e o mesmo valor aos outros três. Com esses pesos, a coalizão $\{2,3\}$, que perde, pesaria tanto quanto $\{1,2\}$, que vence. O modiclus, por outro lado, recupera as proporções dos pesos originais:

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

- É eficiente e covariante, trata igualmente jogadores simétricos e dá 0 aos jogadores nulos.
- É individualmente racional nos jogos superaditivos.
- Nos [jogos convexos](convex_games.md), pertence ao núcleo (Sudhölter, 1997).
- Nos jogos de **soma constante**, em que $v(S) + v(N \setminus S) = v(N)$, temos $v = v^*$, e o modiclus coincide com o prenucleolus.
- **Não** é aditivo e, em geral, não pertence ao núcleo nem satisfaz a [propriedade do jogo reduzido](reduced_games.md) de Davis e Maschler.

!!! tip "Quando usar"
    Prefira o **nucleolus** quando a preocupação é evitar que grupos saiam do acordo. Prefira o **modiclus** quando o poder de bloquear também deve contar, como em votações e em mercados com dois lados organizados.

Como o cálculo compara todos os pares de coalizões, seu custo cresce muito depressa com o número de jogadores. Alguns tempos medidos estão em [Desempenho e limites](../guides/performance.md).
