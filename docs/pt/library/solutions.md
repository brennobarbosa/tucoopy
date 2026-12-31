# Soluções pontuais

As funções de `tucoopy.solutions` recebem um jogo e devolvem uma única alocação. O guia [Escolhendo uma solução](../guides/choose_solution.md) ajuda a decidir qual usar.

## Baseadas em contribuições marginais

- [`shapley_value`](../reference/solutions/shapley.md): valor de Shapley, com versões ponderada e por amostragem
- [`banzhaf_value`](../reference/solutions/banzhaf.md): valor de Banzhaf, com ou sem normalização
- [`owen_value`](../reference/solutions/owen.md): valor de Owen, para jogadores organizados em uniões
- [`myerson_value`](../reference/solutions/myerson.md): valor de Myerson, em que um grafo limita a cooperação

## Baseadas em reclamações

Estas funções precisam de um [backend de programação linear](../guides/lp_backends.md).

- [`nucleolus`, `prenucleolus`](../reference/solutions/nucleolus.md), com as versões per capita, proporcional e de ruptura
- [`modiclus`](../reference/solutions/modiclus.md): exige o valor de todas as $2^n$ coalizões

Estas não precisam:

- [`exact_nucleolus`, `exact_prenucleolus`](../reference/solutions/exact.md): resultado em frações, sem erros de arredondamento
- [`verify_nucleolus`, `verify_prenucleolus`](../reference/solutions/kohlberg.md): verificam uma alocação e mostram como melhorá-la

## Soluções de compromisso

- [`tau_value`](../reference/solutions/tau.md): valor tau, definido para jogos quase-balanceados
- [`gately_point`](../reference/solutions/gately.md): ponto de Gately, em que todos têm a mesma propensão a romper o acordo

## Escolha pelo nome

- [`solve`](../reference/solutions/solve.md): chama o método cujo nome é informado como argumento
