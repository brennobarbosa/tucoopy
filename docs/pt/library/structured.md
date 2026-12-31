# Jogos com estrutura

Um jogo com 40 jogadores tem cerca de um trilhão de coalizões, e nenhum computador percorre todas elas. Na prática, porém, ninguém lista um trilhão de valores: o jogo vem de uma regra e de alguns números. As funções de `tucoopy.structured` recebem diretamente esses números.

| Jogo | Dados | Valor de Shapley | Nucleolus |
|---|---|---|---|
| [Aeroporto](../reference/structured/airport.md) | custo de cada jogador | `airport_shapley` | `airport_nucleolus` |
| [Falência](../reference/structured/bankruptcy.md) | dívidas e patrimônio | `bankruptcy_shapley` (inteiros) | `bankruptcy_nucleolus` |
| [Regras](../reference/structured/rules.md) | quem precisa entrar, quem precisa ficar de fora e o valor | `rules_shapley` | – |
| [Votação ponderada](../reference/power/shapley_shubik.md) | pesos e quota (inteiros) | `shapley_shubik_index_weighted_voting` | – |

Com 1.000 jogadores, as funções do aeroporto e `bankruptcy_nucleolus` levam cerca de 1 ms em um computador de mesa. Os resultados são os mesmos da tabela completa: nossos testes comparam os dois caminhos em jogos pequenos.

## Exemplo: uma rede

Quatro cidades querem se conectar. Cada ligação traz um benefício se as duas pontas participam:

```python
from tucoopy.structured import Rule, rules_shapley

links = [Rule([0, 1], 10), Rule([1, 2], 4), Rule([2, 3], 6), Rule([0, 3], 2)]
print(rules_shapley(4, links))  # [6.0, 7.0, 5.0, 4.0]
```

O valor de cada ligação é dividido igualmente entre as pontas. Para usar outras funções da biblioteca com esse jogo, construa-o com `rules_game(4, links)`. Nesse caso, as coalizões voltam a ser percorridas, e por isso esse caminho só serve para jogos com poucos jogadores.

## Que jogos podem ser escritos como regras?

Todos, mas só vale a pena quando as regras são poucas. Além das redes, são bons candidatos os projetos que dependem de certos parceiros e os benefícios que desaparecem quando um concorrente entra (`absent`).
