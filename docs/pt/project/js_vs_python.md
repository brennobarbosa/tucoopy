# Python e JavaScript

O projeto tem duas partes complementares, cada uma em seu próprio repositório:

- **`tucoopy`**, em Python, contém os métodos da teoria dos jogos cooperativos, incluindo os cálculos mais pesados, e exporta os resultados em JSON;
- **`tucoopjs`**, em TypeScript, publicado como `@tucoopjs/core`, **valida, completa e desenha** esses resultados no navegador.

## O que liga os dois projetos

Os projetos se comunicam apenas pelo **formato JSON**, definido por dois esquemas:

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

A organização interna de cada um pode mudar livremente, desde que esses esquemas continuem sendo respeitados.

## O que o JavaScript consegue calcular

Se o arquivo recebido contém apenas o jogo e a série de alocações, o `@tucoopjs/core` pode calcular parte da análise no próprio navegador, por meio da função `deriveAnalysis(spec, opts)`, no arquivo `src/compute.ts` do repositório `tucoopjs`. Para jogos pequenos, ela obtém:

- em `analysis.solutions`, os valores de Shapley e de Banzhaf, este também na versão normalizada, com custo $O(n 2^n)$;
- em `analysis.sets`:
    - os vértices do conjunto de imputações, cujo cálculo é imediato;
    - os vértices do núcleo, obtidos pela combinação das restrições ativas;
    - os vetores marginais que geram o conjunto de Weber, com custo $n!$.

Por padrão, isso só é feito quando `n_players <= 4`, limite que pode ser alterado pela opção `maxPlayers`. Além disso, não há no navegador um solver de programação linear, de modo que os métodos que dependem dele não estão disponíveis.

## O que deve ser calculado em Python

Como regra prática, devem ser calculados em Python os métodos que usam **programação linear** e os que são numericamente mais delicados:

- least-core, nucleolus e modiclus;
- o teste de balanceamento de Bondareva–Shapley;
- o conjunto de barganha, cujo cálculo é caro;
- kernel e prekernel, que usam métodos iterativos;
- vértices e projeções em dimensões maiores.

O fluxo recomendado tem três etapas:

1. O Python calcula as soluções, os conjuntos e os diagnósticos.
2. O resultado é exportado em JSON.
3. O JavaScript desenha o que recebeu e, se necessário, completa o que for barato de calcular.

## Por que manter dois projetos

A separação permite que cada parte se concentre no que faz melhor. O projeto em JavaScript cuida da **visualização** e permanece leve, sem dependências pesadas. O projeto em Python cuida da **correção** dos algoritmos e dos **diagnósticos**, podendo contar com bibliotecas como SciPy e NumPy.

Sem essa divisão, o renderizador acabaria se tornando uma biblioteca numérica pesada, e a biblioteca Python ficaria presa às decisões de desenho.

## Veja também

- O `README.md` do repositório `tucoopjs`, que explica como usar o renderizador e a função `deriveAnalysis`.
- [Especificação de animação](../guides/animation_spec.md), que mostra como gerar os arquivos em Python.
- [Conteúdo de `analysis`](../guides/analysis_contract.md), que descreve os campos da análise.
