# Performance, limites e custos computacionais

Esta página resume os principais **custos assintóticos** no `tucoopy` e como escolher limites práticos para jogos maiores.

## Regra de ouro

- Quase tudo que "varre coalizões" é pelo menos $O(2^n)$.
- Quase tudo que "varre permutações" é $O(n!)$.
- Quase tudo que "enumera vértices de politopo" explode com o número de restrições e dimensão.

Quando $n$ cresce, a estratégia recomendada é:

- preferir **amostragem** (pontos e/ou permutações),
- gerar `analysis.bundle` (tabelas e resumos) em vez de tentar "desenhar o simplex inteiro",
- limitar a geometria exata a $n$ pequeno.

## Tabela rápida (ordem de grandeza)

| Objeto / rotina | Custo típico | Observação |
|---|---:|---|
| Scans por coalizão (ex.: excessos) | $O(2^n)$ | depende de ter `v(S)` acessível / cache |
| Shapley (exato, tabular) | $O(n 2^n)$ | via soma sobre subcoalizões / DP |
| Banzhaf (exato, tabular) | $O(n 2^n)$ | similar ao Shapley em custo |
| Nucleolus / least-core / balancedness | vários LPs | cada LP pode ter muitas restrições (coalizões) |
| Weber set (exato) | $O(n!)$ | só viável para $n$ pequeno |
| Poliedros (vértices) | exponencial | vértices não escalam para $n$ grande |
| Hit-and-run (amostragem) | vários passos | requer set **limitado** e um ponto inicial (LP) |

## Tempos medidos

Tempos de referência para um jogo convexo aleatório em um computador de mesa. Servem para comparar métodos, não como garantia.

| Rotina | Tempo |
|---|---|
| `shapley_value` | 0,1 s com 15 jogadores, 7 s com 20 |
| `nucleolus` | 0,1 s com 10 jogadores, 0,3 s com 14 |
| `LeastCore(g).epsilon` | 0,2 s com 14 jogadores, 0,9 s com 16 |
| `modiclus` | 0,5 s com 8 jogadores, 8 s com 10 |
| `kernel` | 0,5 s com 14 jogadores, 16 s com 16 |
| `Core(g).vertices()` | 0,9 s com 5 jogadores, mais de 40 s com 6 |

## Recomendações práticas por família

### Soluções pontuais

- Para $n$ pequeno (até ~10-12): `shapley_value`, `normalized_banzhaf_value` e afins podem ser usados exatos, desde que o jogo esteja "completo" (tabular).
- Para $n$ maior:
  - prefira aproximar Shapley por amostragem de permutações (quando disponível),
  - `nucleolus` e `modiclus` resolvem um LP por etapa sobre todas as coalizões (todos os pares, no modiclus); defina limites claros.

### Geometria (sets / politopos)

- `PolyhedralSet.extreme_points(...)` é para visualização em dimensão baixa.
- Para projeções quando $n$ cresce, prefira `project(..., approx_n_points=...)` (amostragem + projeção de pontos).

### Jogos simples / índices de poder

- Se você consegue representar o jogo simples de forma compacta (ex.: weighted voting), índices como Banzhaf/SSI tendem a escalar melhor do que varrer todos os subconjuntos cegamente.
- Em jogos simples tabulares, ainda existe custo $O(2^n)$ para muita coisa.

### Weber set

O Weber set é o fecho convexo de vetores marginais. O gerador exato tem tamanho $n!$, entao:

- para $n$ pequeno: usar `WeberSet.points()` e `WeberSet.poly` (quando `n in {2,3}`),
- para $n$ maior: usar `WeberSet.sample_points(...)` e tratar o resultado como uma nuvem (não como um politopo exato).

## Backends e dependências

- Rotinas LP dependem de um backend (recomendado: SciPy/HiGHS). Veja [Backends de LP](lp_backends.md).
- Algumas rotinas de performance usam NumPy quando disponível (extra `tucoopy[fast]`).

## Checklist de "o que fazer quando ficar lento"

1. Verifique se o jogo está completo/tabular (quando a rotina assume isso).
2. Reduza `max_players` / `max_dim` / `max_points`.
3. Troque vértices por amostragem (`sample_points_*`) e projeção aproximada.
4. Se há LP, confirme que SciPy está instalado e sendo usado.
