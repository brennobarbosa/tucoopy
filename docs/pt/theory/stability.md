# Estabilidade: bloqueio e núcleo (Core)

Até aqui, descrevemos o conjunto das imputações: divisões que usam todo o valor e garantem que ninguém sai pior do que agindo sozinho.

Mas ainda falta uma pergunta essencial.

Mesmo que uma divisão pareça razoável, ela é **sustentável**?

Ou seja:

> Existe algum grupo de jogadores que preferiria sair da grande coalizão e fazer um acordo por conta própria?

Essa é a ideia central por trás da **estabilidade** em jogos cooperativos.

---

## A ideia de “desvio” em jogos cooperativos

Considere uma imputação $x \in \mathbb{R}^n$.
Ela diz quanto cada jogador recebe quando todos cooperam.

Agora pegue uma coalizão $S \subseteq N$. Esse grupo sabe que, se se separar, consegue gerar $v(S)$.

A pergunta é: será que eles conseguem dividir $v(S)$ **entre eles** de um jeito que deixe **todo mundo em $S$ estritamente melhor** do que em $x$?

Se sim, então $x$ não se sustenta: aquele grupo tem incentivo para romper o acordo.

---

## Pagamento total de uma coalizão

Dado um vetor $x$, vamos escrever o total que $x$ dá para uma coalizão $S$ como

$$
x(S) := \sum_{i\in S} x_i.
$$

Essa notação é útil porque a coalizão compara “quanto recebe no acordo atual” com “quanto consegue garantir sozinha”.

---

## Bloqueio

Dizemos que uma coalizão $S$ pode **bloquear** uma imputação $x$ se ela consegue garantir valor suficiente para melhorar a vida de todos dentro de $S$.

Uma condição simples (e muito usada) para isso é:

$$
v(S) > x(S).
$$

!!! tip "Interpretação"
    O grupo $S$ consegue gerar mais do que está recebendo no acordo atual, e portanto tem “margem” para propor um acordo alternativo que beneficie seus membros.

> Se existe algum $S$ que bloqueia $x$, então $x$ não é estável: há um desvio coalicional plausível.

---

## O núcleo (Core)

O **núcleo** é o conjunto de imputações que **não podem ser bloqueadas por nenhuma coalizão**.

Em termos práticos: são as divisões em que *ninguém*, em nenhum grupo, tem incentivo para abandonar o acordo.

Matematicamente, o núcleo é o conjunto de alocações $x$ tais que:

$$
\sum_{i \in N} x_i = v(N)
\quad\text{e}\quad
x(S) \ge v(S)\; \text{para todo } S \subseteq N.
$$

A condição $x(S) \ge v(S)$ diz:

> “qualquer coalizão $S$ já recebe pelo menos o que conseguiria garantir sozinha”.

---

## Lendo isso geometricamente (caso de 3 jogadores)

No caso $n=3$, o conjunto das imputações é um triângulo (como você viu anteriormente).
Cada restrição do tipo

$$
x(S) \ge v(S)
$$

vira um **semi-plano** cortando esse triângulo.

O núcleo é simplesmente a **interseção** de todos esses cortes.

Por isso ele costuma ser um polígono[^1] menor dentro do triângulo — e às vezes… pode nem existir.

[^1]: Em dimensões maiores chamamos de um polítopo, que é a interseção de semiespaços.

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
    "schema_version": "0.1",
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

## Um fato importante: o núcleo pode ser vazio

Mesmo quando a grande coalizão gera muito valor, pode acontecer de não existir nenhuma imputação que satisfaça simultaneamente todas as restrições $x(S) \ge v(S)$.

Intuitivamente, isso ocorre quando as coalizões “parciais” são fortes demais: sempre existe algum grupo capaz de exigir mais do que o acordo atual consegue oferecer sem violar outra restrição.

Quando o núcleo é vazio, precisamos de outras noções de estabilidade — mais flexíveis — como **least-core** e **nucleolus**.

(E é aqui que a teoria começa a ficar realmente interessante.)

---

## Dois exemplos: quando o núcleo existe — e quando não

Para fixar a ideia de núcleo, vale olhar para dois jogos muito simples, ambos com três jogadores.

Eles vão diferir apenas nos valores das coalizões — e isso será suficiente para mudar completamente o comportamento do núcleo.

---

### Um jogo com núcleo não vazio

Considere três jogadores $N=\{1,2,3\}$ com a seguinte função característica:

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
    "schema_version": "0.1",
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

Cada par consegue gerar algum valor, mas nenhum par é “forte demais”.

---

#### Como ficam as restrições do núcleo?

Uma imputação $x=(x_1,x_2,x_3)$ precisa satisfazer:

* **Eficiência**

  $$
  x_1+x_2+x_3 = 100
  $$

* **Estabilidade contra pares**

  $$
  \begin{aligned}
  x_1+x_2 &\ge 60,\\
  x_1+x_3 &\ge 60,\\
  x_2+x_3 &\ge 60.
  \end{aligned}
  $$

Essas três desigualdades cortam o triângulo das imputações, mas **não o destroem**. Por exemplo, a alocação $x = (40,30,30)$ está no núcleo, assim como suas permutações.

O resultado é um pequeno polígono no interior: o núcleo existe.

---

#### Interpretação

Existe espaço para acomodar todos os grupos:

* ninguém sozinho reclama,
* nenhum par consegue oferecer algo melhor a todos os seus membros,
* a grande coalizão é estável.

Nesse tipo de jogo, o núcleo fornece uma noção muito forte de estabilidade.

---

### Um jogo com núcleo vazio

Agora vamos mudar **apenas um detalhe**.

Considere o jogo:

$$
\begin{aligned}
v(\{1\}) &= v(\{2\}) = v(\{3\}) = 0, \\
v(\{1,2\}) &= 60, \\
v(\{1,3\}) &= 60, \\
v(\{2,3\}) &= 60, \\
v(\{1,2,3\}) &= 80.
\end{aligned}
$$

Os pares valem o mesmo que antes, mas agora há menos a dividir. Em relação ao total, eles ficaram muito mais fortes.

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
    "schema_version": "0.1",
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

---

#### O que dá errado?

As restrições passam a ser:

$$
\begin{aligned}
x_1+x_2 &\ge 60,\\
x_1+x_3 &\ge 60,\\
x_2+x_3 &\ge 60.
\end{aligned}
$$

Somando as três desigualdades, obtemos:

$$
2(x_1+x_2+x_3) \ge 180
\quad\Rightarrow\quad
x_1+x_2+x_3 \ge 90.
$$

Mas pela eficiência, sabemos que:

$$
x_1+x_2+x_3 = 80.
$$

Assim, qualquer tentativa de dar mais a um par inevitavelmente tira demais do terceiro jogador, que então passa a preferir formar outro par.

O resultado é que **não existe nenhum ponto** no triângulo das imputações que satisfaça todas as restrições simultaneamente.

O núcleo é vazio.

---

#### Interpretação

Aqui, a cooperação é instável por natureza:

- qualquer acordo que favoreça um grupo cria incentivo para outro grupo desviar,
- não existe divisão “à prova de coalizões”.

Isso não significa que o jogo é mal modelado — apenas que a noção de estabilidade do núcleo é **exigente demais** para esse ambiente.

---

### O que aprendemos com esses dois exemplos?

Duas lições importantes emergem:

1. O núcleo é uma noção **muito forte** de estabilidade.
2. Mesmo em jogos simples, o núcleo pode ser vazio.

Isso nos coloca diante de uma escolha conceitual:

> Quando não existe uma imputação perfeitamente estável, o que devemos procurar?

É aqui que entram conceitos mais refinados — que relaxam a estabilidade absoluta do núcleo e tentam capturar **o quão instável** uma imputação é.

Há um teste exato para saber se o núcleo é vazio, o [teorema de Bondareva–Shapley](balancedness.md). Para medir o tamanho da instabilidade, veja [ε-núcleo e least-core](set_solutions.md).
