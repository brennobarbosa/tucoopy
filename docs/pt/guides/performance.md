# Desempenho e limites

Um jogo com $n$ jogadores tem $2^n$ coalizões, e por isso muitos cálculos ficam caros rapidamente. Esta página mostra o que esperar de cada rotina e o que fazer quando um cálculo demora demais.

## De onde vem o custo

O custo da maioria das rotinas se explica por uma destas três razões:

- as que percorrem todas as coalizões têm custo de pelo menos $O(2^n)$;
- as que percorrem todas as ordens dos jogadores têm custo $O(n!)$;
- as que enumeram os vértices de um politopo têm custo que cresce muito depressa com a dimensão e com o número de restrições.

| Rotina | Custo típico | Observação |
|---|---:|---|
| Excessos e outras varreduras de coalizões | $O(2^n)$ | depende também do custo de obter cada $v(S)$ |
| Shapley e Banzhaf exatos | $O(n 2^n)$ | supõe que todos os valores são conhecidos |
| Nucleolus, least-core e balanceamento | vários problemas de PL | cada problema pode ter uma restrição por coalizão |
| Conjunto de Weber exato | $O(n!)$ | viável apenas para $n$ pequeno |
| Vértices de poliedros | exponencial | viável apenas em dimensões baixas |
| Amostragem de um poliedro (*hit-and-run*) | proporcional ao número de passos | exige um conjunto **limitado** e um ponto inicial, obtido por PL |

## Tempos medidos

Os tempos abaixo foram medidos com um jogo convexo aleatório em um computador de mesa. Eles servem para comparar os métodos entre si e podem ser diferentes na sua máquina.

| Rotina | Tempo |
|---|---|
| `shapley_value` | 0,1 s com 15 jogadores, 7 s com 20 |
| `nucleolus` | 0,1 s com 10 jogadores, 0,3 s com 14 |
| `exact_nucleolus` | 0,01 s com 10 jogadores, 0,2 s com 15 |
| `LeastCore(g).epsilon` | 0,2 s com 14 jogadores, 0,9 s com 16 |
| `modiclus` | 0,5 s com 8 jogadores, 8 s com 10 |
| `kernel` | 0,5 s com 14 jogadores, 16 s com 16 |
| `Core(g).vertices()` | 0,2 s com 6 jogadores, 5 s com 7 (em um jogo convexo, com 5.040 vértices) |

## Recomendações

### Soluções pontuais

Com até cerca de 12 jogadores, você pode usar as versões exatas de `shapley_value`, `normalized_banzhaf_value` e funções semelhantes, desde que o valor de todas as coalizões seja conhecido. Com mais jogadores, considere estimar o valor de Shapley com `shapley_value_sample`.

As funções `nucleolus` e `modiclus` exigem mais cuidado, porque resolvem um problema de PL por etapa. Cada problema envolve todas as coalizões ou, no caso do modiclus, todos os pares de coalizões.

### Conjuntos e poliedros

O método `PolyhedralSet.extreme_points(...)` foi pensado para a visualização em dimensões baixas. Quando houver mais jogadores, prefira projetar uma amostra de pontos com `project(..., approx_n_points=...)`.

O conjunto de Weber é o fecho convexo de $n!$ vetores marginais. Para $n$ pequeno, você pode obter todos os pontos com `WeberSet.points()` e, com 2 ou 3 jogadores, também o poliedro com `WeberSet.poly`. Para $n$ maior, use `WeberSet.sample_points(...)`, lembrando que o resultado é uma nuvem de pontos, e não o conjunto exato.

### Votações

Se o jogo simples for uma votação ponderada com pesos inteiros, prefira `shapley_shubik_index_weighted_voting` e `banzhaf_index_weighted_voting`. Essas funções trabalham diretamente com os pesos e evitam percorrer todas as coalizões, o que permite analisar votações com muito mais jogadores.

### Bibliotecas opcionais

Os métodos de PL são mais rápidos com o SciPy do que com o PuLP, como explicado em [Backends de programação linear](lp_backends.md). Algumas rotinas também usam o NumPy, instalado pelo extra `tucoopy[fast]`.

## Quando um cálculo demora demais

1. Verifique se o jogo contém o valor de todas as coalizões, caso a rotina suponha isso.
2. Reduza os limites `max_players`, `max_dim` ou `max_points`.
3. Troque a enumeração de vértices por amostragem, com as funções `sample_points_*`, ou por uma projeção aproximada.
4. Se o método usa PL, confirme que o SciPy está instalado.
