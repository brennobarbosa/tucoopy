# Estabilidade e núcleo

As imputações distribuem todo o valor e não prejudicam nenhum jogador em comparação com agir sozinho. Isso ainda não garante que o acordo se sustente, porque um **grupo** de jogadores pode perceber que ganharia mais se deixasse a grande coalizão e cooperasse por conta própria. O núcleo reúne as divisões em que isso não acontece.

---

## Quando uma coalizão bloqueia um acordo

Considere uma imputação $x \in \mathbb{R}^n$ e uma coalizão $S \subseteq N$. No acordo, os membros de $S$ recebem juntos

$$
x(S) := \sum_{i\in S} x_i.
$$

Se saírem, terão $v(S)$ para dividir entre si. Dizemos que $S$ **bloqueia** $x$ quando

$$
v(S) > x(S).
$$

Nesse caso, a diferença pode ser repartida de modo que todos os membros de $S$ fiquem em situação estritamente melhor do que em $x$. O grupo tem, portanto, um motivo concreto para romper o acordo.

---

## O núcleo

!!! note "Definição"
    O **núcleo** (em inglês, *core*) é o conjunto das alocações eficientes que nenhuma coalizão bloqueia:

    $$
    \sum_{i \in N} x_i = v(N)
    \quad\text{e}\quad
    x(S) \ge v(S)\; \text{para todo } S \subseteq N.
    $$

Em outras palavras, uma alocação está no núcleo quando cada coalizão já recebe pelo menos o que conseguiria sozinha. Como isso inclui as coalizões de um único jogador, toda alocação do núcleo é uma imputação.

---

## Com dois jogadores: BATNA e ZOPA

O caso mais simples é bem conhecido nos cursos de negociação. Ana e Bia podem abrir uma empresa e ganhar 100 em conjunto. Sem acordo, Ana ganha 40 em outro emprego e Bia ganha 20. Essa alternativa é chamada de **BATNA**, sigla em inglês para a melhor alternativa a um acordo negociado (Fisher e Ury, 1981). Em um jogo, ela é o valor do jogador sozinho: $v(\{1\}) = 40$ e $v(\{2\}) = 20$.

Ana aceita qualquer acordo que pague pelo menos 40, e Bia, qualquer um que pague pelo menos 20. Os acordos que servem a ambas as partes, em que Ana recebe de 40 a 80, formam a **ZOPA**, a zona de acordo possível. Ela é exatamente o núcleo do jogo.

<div
  data-drawing="negotiation"
  data-game='{"players": ["Ana", "Bia"], "v": {"Ana": 40, "Bia": 20, "Ana,Bia": 100}}'
></div>

Se $v(\{1\}) + v(\{2\}) > v(\{1,2\})$, não há ZOPA, e o núcleo é vazio. Caso contrário, há um ganho de $v(\{1,2\}) - v(\{1\}) - v(\{2\})$ a repartir. Dividi-lo ao meio leva ao centro da ZOPA, que é ao mesmo tempo o [valor de Shapley](shapley_value.md) e o [nucleolus](nucleolus.md).

??? example "E em uma venda?"
    Ana tem uma oferta de 300 por uma bicicleta, e Bia pode comprar outra igual por 500. Se Ana vender para Bia ao preço $p$, Ana recebe $p$ e Bia economiza $500 - p$. O jogo é $v(\{1\}) = 300$, $v(\{2\}) = 0$ e $v(\{1,2\}) = 500$, e o seu núcleo é $300 \le p \le 500$.

Com três ou mais jogadores aparece uma novidade: os grupos também têm alternativas. O núcleo leva todas elas em conta.

---

## O núcleo no triângulo

Com três jogadores, as imputações formam um triângulo. Cada condição do tipo

$$
x(S) \ge v(S)
$$

elimina uma parte dele, e o núcleo é o que resta depois de aplicadas todas as condições. O resultado é um polígono[^1], que pode se reduzir a um segmento ou a um ponto, ou mesmo ser vazio.

[^1]: Em dimensões maiores, o núcleo é um politopo, isto é, um conjunto limitado formado pela interseção de semiespaços.

A área verde é o núcleo. Arraste o ponto para fora dela e veja que grupo sairia, ou mude os valores e veja o núcleo diminuir:

<div
  data-drawing="core"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 120}}'
></div>

---

## O núcleo pode ser vazio

Mesmo quando a grande coalizão gera bastante valor, pode não existir nenhuma divisão que satisfaça todas as coalizões ao mesmo tempo. Os dois jogos a seguir ilustram essa diferença. Em ambos, cada par de jogadores vale 60 e os jogadores sozinhos valem 0, e só muda o valor da grande coalizão.

### Um jogo com núcleo não vazio

$$
\begin{aligned}
v(\{1\}) &= v(\{2\}) = v(\{3\}) = 0, \\
v(\{1,2\}) &= 60, \\
v(\{1,3\}) &= 60, \\
v(\{2,3\}) &= 60, \\
v(\{1,2,3\}) &= 100.
\end{aligned}
$$

<div
  data-drawing="core"
  data-python-game="g"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 100}}'
></div>

Uma alocação do núcleo precisa ser eficiente,

$$
x_1+x_2+x_3 = 100,
$$

e satisfazer cada um dos pares:

$$
\begin{aligned}
x_1+x_2 &\ge 60,\\
x_1+x_3 &\ge 60,\\
x_2+x_3 &\ge 60.
\end{aligned}
$$

A alocação $x = (40,30,30)$ cumpre todas essas condições, assim como suas permutações. O total de 100 é suficiente para que cada par receba pelo menos 60, e ainda sobra uma margem de escolha: por isso o núcleo aparece na figura como um triângulo com interior.

A biblioteca verifica essas condições e encontra os vértices do núcleo:

```python
from tucoopy import Game
from tucoopy.geometry import Core

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): 100.0},
)
print(Core(g).contains([40, 30, 30]))  # True
print(Core(g).contains([60, 20, 20]))  # False
print([[round(xi, 6) for xi in x] for x in sorted(Core(g).vertices())])
# [[20.0, 40.0, 40.0], [40.0, 20.0, 40.0], [40.0, 40.0, 20.0]]
```

Na segunda divisão, os jogadores 2 e 3 recebem 40 juntos, mas valem 60. Agora troque o 100 por 80 e execute o exemplo de novo: a lista de vértices fica vazia, e a área verde desaparece do desenho acima. O próximo exemplo explica por quê.

### Um jogo com núcleo vazio

Suponha agora que a grande coalizão gere apenas 80:

$$
\begin{aligned}
v(\{1\}) &= v(\{2\}) = v(\{3\}) = 0, \\
v(\{1,2\}) &= 60, \\
v(\{1,3\}) &= 60, \\
v(\{2,3\}) &= 60, \\
v(\{1,2,3\}) &= 80.
\end{aligned}
$$

<div
  data-drawing="core"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 80}}'
></div>

As condições dos pares são as mesmas de antes. Somando as três desigualdades, cada jogador aparece duas vezes, e obtemos

$$
2(x_1+x_2+x_3) \ge 180
\quad\Rightarrow\quad
x_1+x_2+x_3 \ge 90.
$$

A eficiência, porém, exige que

$$
x_1+x_2+x_3 = 80.
$$

As duas exigências são incompatíveis, e o núcleo é vazio. Qualquer que seja a divisão, algum par recebe menos de 60 e tem interesse em sair. Se esse par for atendido, falta valor para outro, e a negociação nunca chega a um acordo que satisfaça todos.

---

## O que fazer quando o núcleo é vazio

Um núcleo vazio não indica um erro de modelagem. Ele revela uma instabilidade própria da situação: as coalizões menores são fortes demais em relação ao que a grande coalizão tem a oferecer.

Isso leva a duas perguntas, tratadas nas páginas seguintes. A primeira é como saber, a partir de $v$, se o núcleo é vazio, e a resposta é o [teorema de Bondareva–Shapley](balancedness.md). A segunda é o que escolher nesse caso. O [ε-núcleo e o least-core](set_solutions.md) medem o quanto falta para a estabilidade, e o [nucleolus](nucleolus.md) seleciona uma única alocação que torna as reclamações tão pequenas quanto possível.
