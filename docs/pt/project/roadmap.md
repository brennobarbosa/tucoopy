# Roadmap

Esta página acompanha o que já foi feito e o que está planejado para o projeto. Os itens marcados com `(*)` são opcionais ou ficaram para depois.

## 1. Base teórica e estabilidade da API

- [ ] Definir o escopo da primeira versão estável, incluindo o que ficará de fora
- [ ] Fixar a API pública mínima e os caminhos de importação
- [ ] Revisar as tolerâncias numéricas e documentar o parâmetro `tol` e seus limites
- [ ] Padronizar as mensagens de erro, inclusive as que tratam de extras opcionais
- [ ] Revisar o formato JSON, com seus esquemas e exemplos

## 2. Documentação em português

- [ ] Revisar as páginas de teoria
- [ ] Revisar os guias de uso
- [ ] Ampliar a página de exemplos, com casos mais curtos e representativos
- [ ] Revisar a referência da API e acrescentar exemplos às docstrings quando fizer sentido
- [ ] Conferir se todas as páginas aparecem na navegação

## 3. Qualidade

- [x] Executar o `pytest` em Windows e Linux na integração contínua
- [x] Executar o `mypy` em Windows e Linux na integração contínua
- [x] Executar o `mkdocs build`, em inglês e em português, na integração contínua
- [ ] Aumentar a cobertura de testes nas partes de maior risco: programação linear, geometria e diagnósticos
- [ ] Avaliar a paralelização dos trechos mais lentos, como as varreduras de coalizões e a amostragem

## 4. Empacotamento

- [ ] Revisar o `pyproject.toml`: extras, classificadores e versões do Python
- [ ] Revisar o README, com uma tabela curta que associe cada recurso ao extra necessário
- [x] Revisar o `CHANGELOG.md`
- [x] Documentar os passos para lançar uma versão, em [Como contribuir](contributions.md#lancar-uma-versao)

## 5. Depois do lançamento

- [x] (*) Traduzir a documentação para o inglês
- [ ] (*) Integrar opcionalmente uma biblioteca de poliedros, como cddlib ou polymake, para `n>3`
- [ ] (*) Acrescentar outras soluções e outros conjuntos, conforme a necessidade
- [ ] (*) Paralelizar com `concurrent.futures` as tarefas independentes, como permutações, coalizões e amostragem, com controle por `max_workers`
