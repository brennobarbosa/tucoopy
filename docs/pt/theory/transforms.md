# Decomposição e transformações

## Dividendos de Harsanyi

Todo jogo TU é uma combinação linear única de jogos de unanimidade $u_T$, em que $u_T(S) = 1$ se
$T \subseteq S$ e $0$ caso contrário:

$$
v = \sum_{\emptyset \ne T \subseteq N} d(T)\, u_T,
\qquad
d(T) = \sum_{S \subseteq T} (-1)^{|T|-|S|}\, v(S).
$$

Os coeficientes $d(T)$ são os **dividendos de Harsanyi**, isto é, a transformada de Möbius de $v$.
O valor de Shapley divide cada dividendo igualmente: $\phi_i(v) = \sum_{T \ni i} d(T)/|T|$.

## Jogos derivados

- **Dual**: $v^*(S) = v(N) - v(N \setminus S)$, o que sobra para $S$ depois de pagar os demais.
- **Subjogo**: a mesma função restrita às coalizões contidas em $S$.
- **Restrição de Myerson**: uma coalizão recebe a soma dos valores de suas componentes conexas
  em um grafo de comunicação.
- **Álgebra**: escalar, deslocar, somar e subtrair jogos.

```python
from tucoopy import Game
from tucoopy.transforms import dual_game, harsanyi_dividends

g = Game.from_coalitions(n_players=2, values={(0,): 1.0, (1,): 2.0, (0, 1): 5.0})
d = harsanyi_dividends(g)
print(d[0b11])  # 2.0
print(dual_game(g).value(0b01))  # 3.0
```

Veja [a página da biblioteca](../library/transforms.md) para os módulos.
