# Python e JavaScript

O projeto tem duas partes complementares, cada uma em seu próprio repositório:

- **`tucoopy`**, em Python, contém os métodos da teoria dos jogos cooperativos, incluindo os cálculos mais pesados, e exporta os resultados em JSON;
- **`tucoopjs`**, em TypeScript, **desenha** jogos pequenos no navegador, com valores e divisões que podem ser alterados.

## O que liga os dois projetos

Os projetos se comunicam apenas pelo **formato JSON**, definido por dois esquemas:

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

A organização interna de cada um pode mudar livremente, desde que esses esquemas continuem sendo respeitados.

## O que o JavaScript calcula

Os desenhos do `tucoopjs` aceitam o arquivo exportado pelo Python no lugar do jogo, e leem dele apenas o jogo. Como a pessoa pode mudar os valores na tela, as soluções são calculadas de novo no navegador, para jogos com 2 a 4 jogadores:

- o núcleo e o conjunto de imputações;
- o valor de Shapley, com todas as ordens de chegada;
- o nucleolus, rodada a rodada.

Os testes do `tucoopjs` conferem que esses resultados são iguais aos do Python. Veja [Jogos do Python](https://brennobarbosa.github.io/tucoopjs/pt/guides/python/).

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
3. O JavaScript desenha o jogo, e a divisão calculada em Python pode ser o ponto de partida.

## Por que manter dois projetos

A separação permite que cada parte se concentre no que faz melhor. O projeto em JavaScript cuida da **visualização** e permanece leve, sem dependências pesadas. O projeto em Python cuida da **correção** dos algoritmos e dos **diagnósticos**, podendo contar com bibliotecas como HiGHS e NumPy.

Sem essa divisão, o renderizador acabaria se tornando uma biblioteca numérica pesada, e a biblioteca Python ficaria presa às decisões de desenho.

## Veja também

- A [documentação do `tucoopjs`](https://brennobarbosa.github.io/tucoopjs/pt/), que apresenta cada desenho.
- [Especificação de animação](../guides/animation_spec.md), que mostra como gerar os arquivos em Python.
- [Conteúdo de `analysis`](../guides/analysis_contract.md), que descreve os campos da análise.
