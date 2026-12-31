# Geometria (conjuntos de alocações)

`tucoopy.geometry` representa soluções que são conjuntos. A maioria das classes oferece `contains`, `vertices` e amostragem.

## Estabilidade

- [`Core`](../reference/geometry/core_set.md): nenhuma coalizão ganha ao sair
- [`EpsilonCore`](../reference/geometry/epsilon_core_set.md): o núcleo com uma tolerância
- [`LeastCore`](../reference/geometry/least_core_set.md): a menor tolerância que ainda deixa solução
- [`KernelSet`, `PreKernelSet`](../reference/geometry/kernel_set.md): ameaças equilibradas entre pares de jogadores
- [`BargainingSet`](../reference/geometry/bargaining_set.md): toda objeção tem uma contraobjeção

## Conjuntos de referência

- [`ImputationSet`, `PreImputationSet`](../reference/geometry/imputation_set.md): alocações eficientes, com ou sem racionalidade individual
- [`CoreCover`](../reference/geometry/core_cover_set.md): entre direitos mínimos e pagamentos de utopia
- [`ReasonableSet`](../reference/geometry/reasonable_set.md): ninguém recebe mais que sua maior contribuição
- [`WeberSet`](../reference/geometry/weber_set.md): fecho convexo dos vetores marginais

## Ferramentas

- [`PolyhedralSet`](../reference/geometry/polyhedron.md): o poliedro por trás desses conjuntos
- [`sample_imputation_set`](../reference/geometry/sampling.md): pontos aleatórios
- [`project_allocation`](../reference/geometry/projection.md): coordenadas para desenhar
