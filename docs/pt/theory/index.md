# Uma introdução à teoria dos jogos cooperativos

A **Teoria dos Jogos** estuda situações em que nossos resultados dependem não apenas das nossas decisões, mas também das escolhas dos outros.

Isso acontece o tempo todo: em negociações, mercados, projetos colaborativos, infraestrutura compartilhada, coalizões políticas — e até na decisão cotidiana entre cooperar ou agir sozinho.

Na teoria dos jogos cooperativos, porém, o foco muda.

Em vez de perguntar:

> *“Qual jogada devo fazer agora?”*

fazemos uma pergunta diferente. Mais simples. E, muitas vezes, mais prática:

> **O que ganhamos ao cooperar — e como devemos dividir esse ganho?**

Imagine um grupo de agentes capazes de formar alianças. Sozinho, cada um consegue gerar algum valor. Juntos, frequentemente conseguem gerar muito mais.

Mas o ponto realmente interessante não é apenas que a cooperação cria valor.

É que **grupos diferentes criam quantidades diferentes de valor**.

Algumas coalizões são fortes. Outras são fracas. Certos participantes são decisivos em algumas combinações, e quase irrelevantes em outras.

A teoria dos jogos cooperativos surge exatamente para descrever e analisar essa estrutura da cooperação.

Aqui, não nos concentramos em decisões passo a passo nem em estratégias individuais. Assumimos algo diferente: que os participantes podem firmar acordos vinculantes[^1].

[^1]: Um acordo é dito vinculante quando não há possibilidade de *blefe*. Se os agentes fazem um acordo, não é possível que algum deles deixe de cumpri-lo.

O objeto central deixa de ser a estratégia e passa a ser a **estrutura de valor das coalizões** — isto é, quanto cada grupo possível consegue gerar quando coopera.

A partir daí, começamos a fazer perguntas como:

* Quem é essencial para que a cooperação funcione?
* Quais acordos são estáveis, no sentido de que nenhum grupo tem incentivo para abandoná-los?
* O que significa, na prática, uma divisão “justa” do resultado?
* Até que ponto o resultado depende de poder de barganha ou de regras de votação?

Perguntas diferentes levam a conceitos de solução diferentes.

Alguns priorizam **justiça** e **simetria**.
Outros enfatizam **estabilidade** e **resistência a desvios**.
Outros ainda capturam **influência** ou **poder** dentro do grupo.

Nenhum deles é universalmente “correto”. Cada um reflete uma maneira particular de enxergar a cooperação.

Um exemplo ajuda a visualizar isso.

Imagine que a construção de um gasoduto poderia beneficiar várias empresas interessadas. Construí-lo é caro demais para uma única empresa. Mas, quando várias se juntam, o projeto se torna viável.

Diferentes grupos de empresas conseguem viabilizar o projeto de formas distintas e, portanto, gerar custos de construção diferentes.

Surge então a pergunta natural:

> Como dividir, de forma razoável, o custo — ou o benefício — dessa cooperação?

A teoria dos jogos cooperativos fornece as ferramentas para descrever situações como essa e comparar diferentes formas de repartir o valor criado quando agentes decidem cooperar.

---

## Como ler esta parte

As primeiras páginas constroem **intuição**. As seguintes têm o tom de um livro-texto: definição, teorema, demonstração e exemplo numérico. As demonstrações ficam recolhidas, e é possível seguir o texto sem abri-las.

| Pergunta | Páginas |
|---|---|
| Como descrever a cooperação? | [Jogos TU](tu_games.md), [Alocações](allocations.md), [Notação](notation.md) |
| Que tipos de jogo existem? | [Classes de jogos](game_classes.md), [Jogos convexos](convex_games.md), [Transformações](transforms.md) |
| Que acordos resistem a desvios? | [Estabilidade e núcleo](stability.md), [Bondareva–Shapley](balancedness.md), [Dominação](domination.md), [ε-núcleo](set_solutions.md) |
| E quando há ameaças e respostas? | [Conjunto de barganha e kernel](bargaining_set.md), [Nucleolus](nucleolus.md), [Modiclus](modiclus.md) |
| O que é uma divisão justa? | [Soluções e axiomas](axioms.md), [Valor de Shapley](shapley_value.md), [Jogos reduzidos](reduced_games.md) |
| Quem manda em uma votação? | [Jogos simples](simple_games.md), [Índices de poder](power.md) |

Para comparar tudo em uma página, veja a [visão geral das soluções](solution_concepts.md). Para praticar, os [exercícios resolvidos](exercises.md).

Vários exemplos usam o mesmo gasoduto com três empresas, para que você veja como cada conceito responde à mesma situação:

| Solução | Empresa 1 | Empresa 2 | Empresa 3 |
|---|---|---|---|
| Valor de Shapley | 33,33 | 38,33 | 28,33 |
| Nucleolus | 33,33 | 43,33 | 23,33 |
| Modiclus | 36,67 | 36,67 | 26,67 |
| Myerson, sem a ligação 1–3 | 23,33 | 58,33 | 18,33 |

Se, ao final, você conseguir olhar para uma alocação e dizer quais princípios ela respeita e quais sacrifica, então já terá entendido a essência da teoria dos jogos cooperativos.

O desenvolvimento segue de perto a organização de Peleg e Sudhölter, *Introduction to the Theory of Cooperative Games*. Veja as [referências](../project/references.md).
