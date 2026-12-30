# Soluções (uma alocação)

`tucoopy.solutions` devolve uma alocação por jogo. Para escolher, veja [Escolhendo uma solução](../guides/choose_solution.md).

## Baseadas em contribuições marginais

- [`shapley_value`](../reference/solutions/shapley.md): com variantes ponderada e por amostragem
- [`banzhaf_value`](../reference/solutions/banzhaf.md): bruto e normalizado
- [`owen_value`](../reference/solutions/owen.md): jogadores agrupados em uniões
- [`myerson_value`](../reference/solutions/myerson.md): cooperação limitada por um grafo

## Baseadas em reclamações (precisam de um backend de LP)

- [`nucleolus`, `prenucleolus`](../reference/solutions/nucleolus.md)
- [`modiclus`](../reference/solutions/modiclus.md): precisa do valor de todas as $2^n$ coalizões

## Compromissos

- [`tau_value`](../reference/solutions/tau.md): apenas jogos quase-balanceados
- [`gately_point`](../reference/solutions/gately.md): igual propensão a romper

## Pelo nome

- [`solve`](../reference/solutions/solve.md): chama um método a partir do nome
