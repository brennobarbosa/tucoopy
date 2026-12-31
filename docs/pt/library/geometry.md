# Geometria: conjuntos de alocações

Algumas soluções não são uma única alocação, e sim um conjunto delas. O subpacote `tucoopy.geometry` representa esses conjuntos. A maioria das classes permite verificar se uma alocação pertence ao conjunto (`contains`), obter seus vértices (`vertices`) e sortear pontos.

## Estabilidade

- [`Core`](../reference/geometry/core_set.md): alocações que nenhuma coalizão tem interesse em abandonar
- [`EpsilonCore`](../reference/geometry/epsilon_core_set.md): o núcleo com uma tolerância para pequenas insatisfações
- [`LeastCore`](../reference/geometry/least_core_set.md): o ε-núcleo com a menor tolerância possível
- [`KernelSet`, `PreKernelSet`](../reference/geometry/kernel_set.md): alocações em que as ameaças entre pares de jogadores se equilibram
- [`BargainingSet`](../reference/geometry/bargaining_set.md): alocações em que toda objeção de um jogador contra outro tem uma contraobjeção
- [`MasColellBargainingSet`](../reference/geometry/mas_colell_set.md): alocações em que toda objeção de uma coalizão tem resposta de outra

## Conjuntos de referência

- [`ImputationSet`, `PreImputationSet`](../reference/geometry/imputation_set.md): alocações eficientes, com ou sem racionalidade individual
- [`CoreCover`](../reference/geometry/core_cover_set.md): alocações entre os direitos mínimos e os pagamentos de utopia
- [`ReasonableSet`](../reference/geometry/reasonable_set.md): alocações em que ninguém recebe mais que sua maior contribuição
- [`WeberSet`](../reference/geometry/weber_set.md): fecho convexo dos vetores marginais

## Ferramentas

- [`PolyhedralSet`](../reference/geometry/polyhedron.md): a representação por desigualdades usada por esses conjuntos
- [`sample_imputation_set`](../reference/geometry/sampling.md): sorteia pontos do conjunto de imputações
- [`project_allocation`](../reference/geometry/projection.md): converte alocações em coordenadas para desenhar
