# Poder em jogos simples

Em um jogo simples, um índice de poder mede com que frequência um jogador muda o resultado.
O jogador $i$ é **crítico** em uma coalizão vencedora $S$ se $S \setminus \{i\}$ é perdedora.

| Índice | O que conta |
|---|---|
| Shapley-Shubik | ordens em que $i$ transforma uma coalizão perdedora em vencedora |
| Banzhaf | coalizões em que $i$ é crítico |
| Coleman | coalizões críticas em relação às vencedoras (impedir) ou perdedoras (iniciar) |
| Johnston | coalizões críticas, divididas entre todos os seus jogadores críticos |
| Deegan-Packel | coalizões vencedoras minimais, divididas igualmente entre os membros |
| Holler (bem público) | coalizões vencedoras minimais que contêm $i$ |
| Rae | coalizões cujo resultado coincide com o voto de $i$ |
| Koenig-Brauninger | fração das coalizões vencedoras que contêm $i$ |

Peso não é poder: com pesos $(50, 49, 1)$ e cota $51$, os jogadores com 49 votos e com 1 voto
têm o mesmo poder.

```python
from tucoopy.games import weighted_voting_game
from tucoopy.power import shapley_shubik_index

g = weighted_voting_game([50, 49, 1], quota=51)
print(shapley_shubik_index(g))  # cerca de [0.667, 0.167, 0.167]
```

`tucoopy.power` também traz dois valores para jogos TU gerais: o **valor de solidariedade**
(Nowak-Radzik), que usa a média das contribuições marginais dentro de cada coalizão, e o
**valor de Shapley igualitário** $\alpha\,\mathrm{Sh} + (1-\alpha)\,v(N)/n$.
