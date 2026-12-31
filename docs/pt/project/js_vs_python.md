# JS vs Python (projetos paralelos)

Dois projetos se complementam, cada um em seu repositório:

- **`tucoopy` (Python)**: biblioteca de teoria dos jogos cooperativos (TU), com métodos pesados (LP, varreduras maiores, diagnósticos completos) e geração de JSON.
- **`tucoopjs` / `@tucoopjs/core` (TypeScript/JS)**: runtime leve para **validar, completar análises baratas e renderizar** specs no browser (Canvas).

## Contrato de compatibilidade

A compatibilidade entre os dois projetos é pelo **contrato JSON** (schemas), não pela arquitetura interna:

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

Recomendação: trate o schema como a "interface" entre os projetos.

## O que o JS consegue computar sozinho (client-side)

O `@tucoopjs/core` tem um modo de "completar" o spec quando ele chega "cru" (apenas `game` + `series`):

- `analysis.solutions` (quando viável para `n` pequeno):
  - Shapley (enumeração direta, custo $O(n 2^n)$)
  - Banzhaf e Banzhaf normalizado (enumeração direta)
- `analysis.sets` (quando viável para `n` pequeno):
  - vértices do **imputation set** (simplex deslocado; barato)
  - vértices do **core** (enumeração por ativação de restrições + solve linear; pensado para `n` pequeno)
  - pontos geradores do **Weber set** (vetores marginais por permutações; custo $n!$)

Essas computações estão concentradas em:

- `src/compute.ts` (repositório `tucoopjs`) (`deriveAnalysis(spec, opts)`)

Limites:

- Por padrão, o JS só tenta completar `analysis` se `n_players <= 4` (`maxPlayers`).
- Não há backend de LP no browser: o JS evita algoritmos que exigem solver.

## O que deve ficar no Python (offline ou backend)

Regra prática: tudo que depende de **LP** ou algoritmos mais instáveis/numericamente delicados deve ser computado no Python.

Exemplos típicos:

- least-core, nucleolus, modiclus (LP)
- balancedness (Bondareva-Shapley via LP)
- bargaining set (caro; sampling/LP)
- kernel/pre-kernel (iterativo; pode exigir rotinas numéricas e cuidados com degenerescência)
- enumeração de vértices/projeções para dimensões maiores

O pipeline recomendado é:

1. Rodar o Python para computar `analysis` (soluções, sets, diagnósticos).
2. Exportar o spec JSON.
3. O JS só **renderiza** e, opcionalmente, completa o que estiver faltando e for barato.

## Por que manter separado?

- JS: foco em **experiência de visualização** e runtime leve (zero dependências pesadas).
- Python: foco em **correção**, **diagnósticos** e algoritmos clássicos (com dependências opcionais como `scipy/numpy`).

Isso evita que:

- o JS vire uma biblioteca numérica pesada, e
- o Python fique "preso" ao design do renderer.

## Veja também

- `README.md` do repositório `tucoopjs` (como usar o renderer e `deriveAnalysis`)
- [Especificação de animação](../guides/animation_spec.md) (como gerar specs no Python)
- [Contrato de analysis](../guides/analysis_contract.md) (o que entra em `analysis`)

