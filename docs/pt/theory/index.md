# Uma introdução à teoria dos jogos cooperativos

A **teoria dos jogos** estuda situações em que o resultado de cada um depende também das escolhas dos outros. É o que acontece em negociações, mercados, projetos em equipe, obras compartilhadas e alianças políticas.

Boa parte da teoria pergunta qual é a melhor jogada para cada participante. A teoria dos jogos **cooperativos** parte de outra pergunta:

> Quanto ganhamos ao cooperar, e como devemos dividir esse ganho?

Imagine, por exemplo, várias empresas interessadas em construir um gasoduto. A obra é cara demais para qualquer uma delas sozinha, mas torna-se viável quando algumas se juntam. Como cada grupo de empresas tem recursos e localizações diferentes, alguns grupos conseguem um resultado melhor do que outros. Se todas decidirem cooperar, como repartir de forma razoável o benefício da obra?

Para responder, não basta saber quanto o projeto rende no total. É preciso saber também quanto **cada grupo** conseguiria por conta própria, pois é isso que determina a força de cada empresa na negociação. Uma empresa pode ser indispensável em certas combinações e quase irrelevante em outras.

## O que a teoria descreve

Na abordagem cooperativa, supomos que os participantes podem firmar acordos vinculantes[^1]. Por isso, deixamos de lado a sequência de decisões e as estratégias individuais e nos concentramos na **estrutura de valor das coalizões**, isto é, no quanto cada grupo possível consegue gerar quando coopera.

[^1]: Um acordo é vinculante quando seu cumprimento está garantido: depois de firmado, nenhuma das partes pode deixar de cumpri-lo.

A partir dessa informação, a teoria investiga perguntas como estas:

- Quem é essencial para que a cooperação funcione?
- Quais acordos são estáveis, no sentido de que nenhum grupo tem interesse em abandoná-los?
- O que significa dividir o resultado de forma justa?
- Quanto poder cada participante tem em uma votação?

Cada pergunta leva a um conceito de solução diferente. Alguns conceitos dão prioridade à **justiça** da divisão, outros à **estabilidade** do acordo, e outros medem a **influência** de cada participante. Nenhum deles é o correto em todas as situações, e boa parte do interesse da teoria está em entender o que se ganha e o que se perde com cada escolha.

---

## Como ler esta parte

As primeiras páginas desenvolvem a intuição e quase não exigem matemática. As seguintes têm a forma de um livro-texto, com definições, teoremas, demonstrações e exemplos numéricos. As demonstrações ficam recolhidas, e você pode acompanhar o texto sem abri-las.

| Pergunta | Páginas |
|---|---|
| Como descrever a cooperação? | [Jogos TU](tu_games.md), [Alocações](allocations.md), [Notação](notation.md) |
| Que tipos de jogo existem? | [Classes de jogos](game_classes.md), [Jogos convexos](convex_games.md), [Transformações](transforms.md) |
| Que acordos resistem a desvios? | [Estabilidade e núcleo](stability.md), [Bondareva–Shapley](balancedness.md), [Dominação](domination.md), [ε-núcleo](set_solutions.md) |
| E quando há ameaças e respostas? | [Conjunto de barganha e kernel](bargaining_set.md), [Nucleolus](nucleolus.md), [Modiclus](modiclus.md) |
| O que é uma divisão justa? | [Soluções e axiomas](axioms.md), [Valor de Shapley](shapley_value.md), [Jogos reduzidos](reduced_games.md) |
| E se faltarem valores? | [Jogos incompletos](incomplete_games.md) |
| Quem manda em uma votação? | [Jogos simples](simple_games.md), [Índices de poder](power.md) |

A [visão geral das soluções](solution_concepts.md) compara os principais conceitos em uma única página, e os [exercícios resolvidos](exercises.md) servem para praticar.

Vários exemplos usam o mesmo cenário, a construção e o compartilhamento de um gasoduto por três empresas, para que você possa ver como cada conceito responde à mesma situação. A tabela abaixo mostra quanto cada empresa recebe segundo quatro soluções:

| Solução | Empresa 1 | Empresa 2 | Empresa 3 |
|---|---|---|---|
| Valor de Shapley | 33,33 | 38,33 | 28,33 |
| Nucleolus | 33,33 | 43,33 | 23,33 |
| Modiclus | 36,67 | 36,67 | 26,67 |
| Valor de Myerson, quando as empresas 1 e 3 não negociam diretamente | 23,33 | 58,33 | 18,33 |

O desenvolvimento segue de perto a organização de Peleg e Sudhölter, *Introduction to the Theory of Cooperative Games*. Essa e outras obras estão nas [referências](../project/references.md).
