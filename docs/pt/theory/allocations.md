# Dividindo o valor: alocações e imputações

A função característica informa quanto cada grupo consegue gerar, mas não diz quanto cada jogador recebe. Nesta página definimos o que é uma divisão do valor e quais divisões vale a pena considerar.

---

## Alocações

Uma divisão é representada por um vetor

$$
x = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n,
$$

chamado de **alocação**, em que $x_i$ é o pagamento do jogador $i$. A alocação descreve o resultado final da negociação: ela diz quanto cada um recebe, sem explicar como se chegou ao acordo.

Muitos vetores não fazem sentido como acordo. Duas exigências básicas ajudam a separar as divisões razoáveis das demais.

---

## Distribuir todo o valor

Se os jogadores juntos geram $v(N)$, é natural exigir que esse valor seja distribuído por inteiro:

$$
\sum_{i \in N} x_i = v(N).
$$

Essa condição é chamada de **eficiência**. Uma soma menor que $v(N)$ desperdiçaria parte do valor, e uma soma maior prometeria algo que não existe.

---

## Ninguém recebe menos do que conseguiria sozinho

Cada jogador consegue gerar $v(\{i\})$ por conta própria. Se o acordo lhe oferecesse menos do que isso, ele não teria motivo para participar. Por essa razão, exigimos também que

$$
x_i \ge v(\{i\}), \quad \text{para todo } i \in N.
$$

Essa condição é chamada de **racionalidade individual**.

---

## Imputações

!!! note "Definição"
    Uma **imputação** é uma alocação que é, ao mesmo tempo, eficiente e individualmente racional. O **conjunto das imputações** é

    $$
    \left\{ x \in \mathbb{R}^n \,:\, \sum_{i \in N} x_i = v(N) \text{ e } x_i \ge v(\{i\}) \ \forall i \right\}.
    $$

Dizer que uma alocação é uma imputação é dizer pouco sobre sua qualidade. Ela distribui todo o valor e não prejudica ninguém em comparação com agir sozinho, mas ainda pode ser injusta ou levar algum grupo a abandonar o acordo.

No [exemplo das três empresas que constroem um gasoduto](tu_games.md), nenhuma empresa gera valor sozinha, e as três juntas geram 100. Tanto $(100, 0, 0)$ quanto uma divisão em partes iguais são imputações.

---

## Visualizando as imputações

Com três jogadores, as imputações formam um triângulo. Cada vértice corresponde à situação em que um jogador fica com todo o ganho da cooperação e os outros recebem apenas o que conseguiriam sozinhos. Quanto mais perto de um vértice, mais favorável ao jogador correspondente é a divisão.

<div
  class="tucoopjs-figure"
  data-tucoopjs-demo="simplex"
  data-tucoopjs-height="600"
  data-tucoopjs-player='{
  "enableBlockingRegionOverlay": false
  }'
  data-tucoopjs-draw='{
  "showCore": false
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

Com $n$ jogadores, a figura é um simplex de dimensão $n-1$. Com quatro jogadores, por exemplo, é um tetraedro.

---

## O próximo passo

Quase todos os conceitos que veremos a seguir são maneiras de escolher uma ou mais alocações entre as que acabamos de descrever. O [núcleo](stability.md) seleciona as divisões que nenhum grupo quer abandonar, o [valor de Shapley](shapley_value.md) procura uma divisão justa segundo as contribuições de cada um, e o [nucleolus](nucleolus.md) busca a divisão que reduz ao máximo as reclamações dos grupos.
