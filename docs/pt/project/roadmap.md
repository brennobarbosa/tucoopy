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

## 5. Depois

- [ ] (*) Acrescentar outras soluções e outros conjuntos, conforme a necessidade
- [ ] (*) Integrar uma biblioteca de poliedros, como cddlib, caso o cálculo em Python não seja suficiente
