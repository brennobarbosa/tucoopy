# Roadmap

Esta página acompanha o que já foi feito e o que está planejado para o projeto. Os itens marcados com `(*)` são opcionais ou ficaram para depois.

## 1. Confiabilidade dos resultados

- [x] Executar o `pytest` e o `mypy` em Windows e Linux na integração contínua
- [x] Testar os módulos pouco cobertos, comparando os resultados com exemplos da literatura e propriedades conhecidas: geradores de jogos, transformações, geometria, conjunto de barganha, diagnósticos e gráficos
- [x] Acelerar o cálculo dos vértices do núcleo e dos demais conjuntos a partir de 6 jogadores

## 2. Estabilidade da API

- [x] Definir o que é público e estável, e os caminhos de importação
- [x] Revisar as tolerâncias numéricas e documentar o parâmetro `tol` e seus limites
- [x] Padronizar as mensagens de erro, inclusive as que tratam de extras opcionais
- [x] Revisar o formato JSON, com seus esquemas e exemplos

## 3. Documentação

- [x] Traduzir a documentação para o inglês
- [x] Revisar as páginas de teoria e os guias em português
- [x] Traduzir a referência da API para o português
- [x] Gerar o site, em inglês e em português, na integração contínua
- [x] Executar os exemplos da referência da API como testes
- [ ] Ampliar a página de exemplos, com casos mais curtos e representativos

## 4. Empacotamento

- [x] Revisar o `pyproject.toml`: extras, classificadores e versões do Python
- [x] Revisar o `CHANGELOG.md`
- [x] Documentar os passos para lançar uma versão, em [Como contribuir](contributions.md#lancar-uma-versao)
- [ ] Enxugar o README

## Rumo a uma referência na área

O tucoopy não pretende ser a biblioteca mais rápida: a página [Outras bibliotecas](other_libraries.md) indica quando vale a pena usar outra. O objetivo é ser a melhor para **estudar, ensinar e pesquisar** jogos cooperativos, com resultados que qualquer pessoa possa conferir e entender. As seções 5 a 9 detalham esse plano, na ordem de prioridade.

## 5. Resultados que podem ser conferidos

- [x] Verificar se uma alocação é o nucleolus pelo critério de Kohlberg e, quando não for, mostrar como melhorá-la
- [x] Calcular o nucleolus e o prenucleolus em frações, sem erros de arredondamento
- [x] Comparar os resultados com a coopgame, uma biblioteca independente, na integração contínua
- [ ] Comparar com os pacotes CoopGame e TUGLab, do R, a partir de resultados guardados no repositório
- [ ] Calcular em frações os vértices do núcleo e o valor de Shapley

## 6. Mais soluções

- [x] Nucleolus per capita, proporcional e de ruptura
- [x] Jogos com valores desconhecidos: limites, valor de Shapley e estabilidade
- [ ] Jogos com vários cenários, com ou sem probabilidades
- [ ] Centro do núcleo
- [ ] Jogos com estruturas de coalizão (valor de Aumann-Drèze)
- [ ] Teste de jogos totalmente balanceados
- [ ] Jogos de sequenciamento e de passe de museu

## 7. Aprender vendo

- [x] Mostrar o nucleolus passo a passo nas páginas de teoria, com o [tucoopjs](https://github.com/brennobarbosa/tucoopjs)
- [x] Mostrar o valor de Shapley como a chegada dos jogadores, um a um
- [x] Mostrar o núcleo de um jogo com valores desconhecidos e como ele muda quando são revelados
- [ ] Desenhar em 3D os jogos com 4 jogadores
- [ ] Acrescentar estudos de caso resolvidos do começo ao fim, com dados reais

## 8. Desempenho

Uma tabela para 16 jogadores tem 65.535 valores, e ninguém a preenche à mão: jogos grandes vêm de uma regra, como pesos e uma quota, ou dívidas e um patrimônio. A prioridade é calcular a partir desses dados, sem percorrer todas as coalizões.

- [x] Jogo do aeroporto: valor de Shapley e nucleolus a partir dos custos
- [x] Jogo de falência: valor de Shapley e nucleolus a partir das dívidas e do patrimônio
- [x] Jogos descritos por regras, como as redes: valor de Shapley a partir das regras
- [x] Redes de distribuição em forma de árvore: valor de Shapley e nucleolus a partir do custo de cada trecho
- [ ] Estudar outros jogos com estrutura: designação, nucleolus de votações ponderadas
- [ ] Acelerar o valor de Shapley com o NumPy
- [ ] Calcular o nucleolus sem gerar todas as restrições de uma vez
- [ ] (*) Integrar uma biblioteca de poliedros, como cddlib, caso o cálculo em Python não seja suficiente

## 9. Ser encontrado e citado

- [ ] Lançar a versão 0.3.0
- [ ] Acrescentar o arquivo `CITATION.cff`, com a forma de citar a biblioteca
- [ ] Submeter um artigo a uma revista de software científico, como o *Journal of Open Source Software*
