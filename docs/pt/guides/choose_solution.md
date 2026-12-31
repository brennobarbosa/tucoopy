# Escolhendo uma solução

Não existe uma solução melhor do que as outras em todas as situações. O ponto de partida deve ser a pergunta que você quer responder:

| Pergunta | Função | O que exige |
|---|---|---|
| Qual é a divisão justa segundo as contribuições de cada um? | `shapley_value` | - |
| Quais divisões nenhuma coalizão quer abandonar? | `Core` | - |
| Se o núcleo é vazio, o que chega mais perto dele? | `LeastCore` | PL |
| Que divisão única torna as reclamações tão pequenas quanto possível? | `nucleolus` | PL |
| E se o poder de bloqueio das coalizões também contar? | `modiclus` | PL |
| Que divisão fica entre o melhor caso e o mínimo garantido de cada um? | `tau_value` | jogo quase-balanceado |
| Em que divisão todos têm o mesmo incentivo para romper o acordo? | `gately_point` | veja abaixo |
| Quem tem mais poder em uma votação? | `shapley_shubik_index`, `banzhaf_index` | jogo simples |

As funções marcadas com PL resolvem problemas de programação linear e precisam de uma biblioteca adicional, como explicado em [Backends de programação linear](lp_backends.md).

## O que convém lembrar

- O valor de Shapley existe para todo jogo, mas pode ficar fora do núcleo.
- O nucleolus pertence ao núcleo sempre que o núcleo é não vazio.
- As funções `tau_value` e `gately_point` lançam `InvalidGameError` quando a solução não está definida para o jogo, em vez de devolver um vetor sem sentido.
- Quando há muitos jogadores, o cálculo exato pode ser inviável. Nesse caso, prefira as estimativas por amostragem descritas em [Trabalhando com jogos grandes](large_games.md).

A página [Comparação das soluções](../theory/solution_concepts.md) explica a ideia por trás de cada conceito.
