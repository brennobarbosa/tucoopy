# Afrouxando a estabilidade: do ε-núcleo ao least-core

Quando o núcleo é vazio, nenhuma imputação é perfeitamente estável. Isso não torna todas as divisões igualmente ruins: algumas geram pequenos incentivos para desvio, outras geram incentivos enormes.

Em vez de exigir estabilidade absoluta, podemos permitir uma folga.

---

## Uma tolerância comum

O núcleo exige $x(S) \ge v(S)$ para toda coalizão. O **$\varepsilon$-núcleo** aceita alocações eficientes em que cada coalizão própria não vazia pode ficar no máximo $\varepsilon$ abaixo disso:

$$
x(N) = v(N),
\qquad
x(S) \ge v(S) - \varepsilon
\quad \text{para todo } \emptyset \ne S \subsetneq N.
$$

- Com $\varepsilon = 0$, este é o núcleo.
- À medida que $\varepsilon$ aumenta, o conjunto cresce. Com três jogadores, cada reta $x(S) = v(S)$ se desloca para fora.
- Para $\varepsilon$ grande o conjunto nunca é vazio, mas tolerar desvios grandes diz pouco.

Por isso, a pergunta útil não é se algum $\varepsilon$-núcleo é não vazio, e sim **qual é a menor tolerância que funciona**.

---

## O least-core

Reduza $\varepsilon$ até o conjunto estar prestes a ficar vazio. O menor valor para o qual ele ainda é não vazio é $\varepsilon^*$, e o conjunto correspondente é o **least-core**:

$$
\varepsilon^* = \min_{x(N) = v(N)} \; \max_{\emptyset \ne S \subsetneq N} \bigl( v(S) - x(S) \bigr).
$$

O sinal de $\varepsilon^*$ diz se o núcleo é vazio:

| $\varepsilon^*$ | Núcleo | Significado |
|---|---|---|
| positivo | vazio | a instabilidade inevitável do jogo |
| zero | não vazio, mas sem folga | o least-core é o próprio núcleo |
| negativo | não vazio | toda coalizão pode receber estritamente mais que seu valor, e o least-core é a parte mais estável do núcleo |

!!! example "Exemplo"
    Três jogadores: sozinhos valem 0 e cada par vale 60.

    - Com $v(N) = 80$, $\varepsilon^* = 20/3$: o núcleo é vazio.
    - Com $v(N) = 100$, $\varepsilon^* = -20/3$: o núcleo é um triângulo, e o least-core é o seu centro.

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

---

## O que ainda falta decidir

O least-core é um **conjunto**: às vezes um ponto, às vezes um segmento ou um polígono. Ele controla a pior reclamação e não diz nada sobre as outras.

O **nucleolus** completa a tarefa. Entre as alocações com a menor pior reclamação, ele minimiza a segunda pior, depois a terceira, até restar uma única alocação. Veja [Conceitos de solução](solution_concepts.md).
