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

## O núcleo no triângulo

Com três jogadores, as imputações formam um triângulo. Cada condição do tipo

$$
x(S) \ge v(S)
$$

elimina uma parte dele, e o núcleo é o que resta depois de aplicadas todas as condições. O resultado é um polígono[^1], que pode se reduzir a um segmento ou a um ponto, ou mesmo ser vazio.

[^1]: Em dimensões maiores, o núcleo é um politopo, isto é, um conjunto limitado formado pela interseção de semiespaços.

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
        { "coalition_mask": 5, "value": 60 },
        { "coalition_mask": 6, "value": 60 },
        { "coalition_mask": 7, "value": 120 }
      ]
    },
    "series": []
  }'
></div>
<div class="tucoopjs-caption">
  Demo (tucoopjs): simplex das imputações + polígono do núcleo (quando não-vazio).
</div>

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
        { "coalition_mask": 5, "value": 60 },
        { "coalition_mask": 6, "value": 60 },
        { "coalition_mask": 7, "value": 100 }
      ]
    },
    "series": []
  }'
></div>
<div class="tucoopjs-caption">
  Demo (tucoopjs): simplex das imputações + polígono do núcleo (quando não-vazio).
</div>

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
        { "coalition_mask": 5, "value": 60 },
        { "coalition_mask": 6, "value": 60 },
        { "coalition_mask": 7, "value": 80 }
      ]
    },
    "series": []
  }'
></div>
<div class="tucoopjs-caption">
  Demo (tucoopjs): simplex das imputações + polígono do núcleo (quando não-vazio).
</div>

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
