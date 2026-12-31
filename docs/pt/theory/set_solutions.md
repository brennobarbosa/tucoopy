# ε-núcleo e least-core

Quando o núcleo é vazio, nenhuma divisão satisfaz todas as coalizões. Isso não quer dizer que todas as divisões sejam igualmente ruins: em algumas, o incentivo para abandonar o acordo é pequeno, e em outras é enorme. Em vez de exigir estabilidade perfeita, podemos admitir uma tolerância e procurar a menor que seja suficiente.

---

## O ε-núcleo

O núcleo exige que $x(S) \ge v(S)$ para toda coalizão. O **$\varepsilon$-núcleo** aceita também as alocações eficientes em que cada coalizão própria não vazia fica no máximo $\varepsilon$ abaixo desse valor:

$$
x(N) = v(N),
\qquad
x(S) \ge v(S) - \varepsilon
\quad \text{para todo } \emptyset \ne S \subsetneq N.
$$

Podemos pensar em $\varepsilon$ como o custo de romper o acordo: uma coalizão só sai se o ganho for maior do que ele.

Com $\varepsilon = 0$, temos o próprio núcleo. À medida que $\varepsilon$ aumenta, o conjunto cresce e, para valores suficientemente grandes, nunca é vazio. Uma tolerância muito grande, porém, diz pouco sobre a estabilidade do acordo. A pergunta mais útil é, por isso, **qual é a menor tolerância que funciona**.

---

## O least-core

Imagine que $\varepsilon$ vá diminuindo até que o conjunto esteja prestes a ficar vazio. O menor valor para o qual o $\varepsilon$-núcleo ainda é não vazio é denotado por $\varepsilon^*$, e o conjunto correspondente é chamado de **least-core**:

$$
\varepsilon^* = \min_{x(N) = v(N)} \; \max_{\emptyset \ne S \subsetneq N} \bigl( v(S) - x(S) \bigr).
$$

O sinal de $\varepsilon^*$ informa se o núcleo é vazio:

| $\varepsilon^*$ | Núcleo | Significado |
|---|---|---|
| positivo | vazio | a instabilidade inevitável do jogo |
| zero | não vazio, mas sem folga | o least-core é o próprio núcleo |
| negativo | não vazio | toda coalizão pode receber estritamente mais que seu valor, e o least-core é a parte mais estável do núcleo |

!!! example "Exemplo"
    Considere três jogadores que sozinhos valem 0 e cujos pares valem 60.

    - Com $v(N) = 80$, temos $\varepsilon^* = 20/3$, e o núcleo é vazio.
    - Com $v(N) = 100$, temos $\varepsilon^* = -20/3$. O núcleo é um triângulo, e o least-core se reduz ao seu centro.

```python
from tucoopy import Game
from tucoopy.geometry import Core, LeastCore

for total in (80.0, 100.0):
    g = Game.from_coalitions(
        n_players=3,
        values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): total},
    )
    print(total, len(Core(g).vertices()), round(LeastCore(g).epsilon, 3))
# 80.0 0 6.667
# 100.0 3 -6.667
```

No desenho, a tolerância diminui até sobrar um único ponto, no jogo em que $v(N) = 80$. Ela nunca chega a zero, porque o núcleo é vazio:

<div
  data-drawing="nucleolus"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 60, "23": 60, "123": 80}}'
></div>

---

## O que ainda falta decidir

O least-core é um **conjunto**, que pode ser um ponto, um segmento ou um polígono. Ele controla a pior reclamação, mas não diz nada sobre as demais, e por isso pode conter várias alocações.

O **nucleolus** completa a escolha. Entre as alocações do least-core, ele minimiza a segunda pior reclamação, depois a terceira, e assim por diante, até restar uma única alocação. Veja [O nucleolus](nucleolus.md).
