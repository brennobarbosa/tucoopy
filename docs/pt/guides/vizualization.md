# Visualização com Matplotlib

O subpacote `tucoopy.viz` desenha figuras estáticas de jogos com dois ou três jogadores. Ele depende do Matplotlib: `pip install "tucoopy[viz]"`.

## Dois jogadores

Ana e Bia ganham 100 juntas. Sozinha, Ana ganha 40, e Bia ganha 20.

```python
from tucoopy import Game
from tucoopy.solutions import nucleolus, shapley_value
from tucoopy.viz import plot_segment, plot_ternary

deal = Game.from_coalitions(
    n_players=2,
    values={(0,): 40.0, (1,): 20.0, (0, 1): 100.0},
    player_labels=["Ana", "Bia"],
)
fig, ax = plot_segment(deal, points_by_label={"shapley": shapley_value(deal), "equal split": [50, 50]})
```

![Uma régua com o valor de Ana embaixo e o de Bia em cima](../assets/viz-two-players.png){ width="640" }

Cada posição é uma divisão: a escala de baixo mostra quanto fica com Ana, e a de cima, quanto fica com Bia. Nas partes sombreadas, uma das duas ganharia mais sozinha. O que sobra é o núcleo, que aqui coincide com o conjunto das imputações.

## Três jogadores

Agora são três sócios, e cada dupla também poderia trabalhar sem o terceiro.

```python
partners = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
    player_labels=["Ana", "Bia", "Caio"],
)
fig, ax = plot_ternary(
    partners,
    points_by_label={"shapley": shapley_value(partners), "nucleolus": nucleolus(partners).x},
)
```

![Um triângulo com o núcleo, o valor de Shapley e o nucleolus](../assets/viz-three-players.png){ width="520" }

Cada ponto do triângulo é uma divisão, e um jogador recebe mais quanto mais perto o ponto está do vértice com o seu nome. Para ler um valor, siga a linha da grade na direção do tracinho ao lado do número.

## Outros conjuntos e pontos

As duas funções aceitam `sets_vertices`, para conjuntos dados pelos vértices, `point_sets`, para nuvens de pontos, e `ax`, para desenhar em uma figura que já existe. Uma alocação que não é eficiente, como o valor de Banzhaf em alguns jogos, aparece na alocação eficiente mais próxima.

`plot_spec_segment` e `plot_spec_ternary` partem de um arquivo exportado como [especificação de animação](animation_spec.md).

Todos os parâmetros estão na referência da API, em [mpl2](../reference/viz/mpl2.md) e [mpl3](../reference/viz/mpl3.md).

Para figuras interativas no navegador, use o [`tucoopjs`](https://brennobarbosa.github.io/tucoopjs/pt/guides/python/). Ele desenha jogos com 2 a 4 jogadores e aceita o mesmo arquivo.
