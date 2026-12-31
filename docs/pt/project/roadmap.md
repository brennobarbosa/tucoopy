# Roadmap (do zero)

Este roadmap foi resetado para iniciar uma nova fase do projeto (lançamento do produto).
Use as caixinhas para acompanhar o andamento.

## Legenda
- `[x]` feito
- `[ ]` pendente
- `(*)` opcional / depois

---

## 1) MVP (mínimo teórico + estabilidade)

- [ ] Definir escopo do MVP (o que entra / o que fica fora)
- [ ] Fixar "API pública mínima" e imports canônicos
- [ ] Revisar numérica / tolerâncias (documentar `tol` e limites)
- [ ] Revisar mensagens de erro (padrão + extras opcionais)
- [ ] Revisar contrato JSON (schema + exemplos)

## 2) Documentação PT (release)

- [ ] Revisar páginas de teoria (mínimo teórico)
- [ ] Revisar guias (quickstart, diagnostics, large games, performance)
- [ ] Revisar página de exemplos (mais exemplos curtos e canônicos)
- [ ] Revisar referência (mkdocstrings): docstrings com exemplos onde fizer sentido
- [ ] Checar navegação do MkDocs (nav completo e sem páginas órfãs)

## 3) Qualidade (CI + testes)

- [x] Rodar `pytest` em Windows e Linux (CI)
- [x] Rodar `mypy` em Windows e Linux (CI)
- [x] Rodar `mkdocs build` (EN + PT) como parte do CI
- [ ] Aumentar cobertura em pontos com maior risco (LP/geometry/diagnostics)
- [ ] Avaliar possibilidade de paralelização (hotspots em loops de coalizões, sampling e scans de excessos)

## 4) Produto (empacotamento)

- [ ] Revisar `pyproject.toml` (extras, classifiers, python_requires)
- [ ] Revisar README do pacote Python (curto, com tabela "feature -> extra")
- [x] Revisar `CHANGELOG.md` (mínimo para release)
- [x] Preparar checklist de release (tag, build, publish): ver [Contribuições](contributions.md#lancar-uma-versao)

## 5) Depois (não bloquear o lançamento)

- [x] (*) Traduzir docs para EN
- [ ] (*) Integração opcional com backend de poliedros (cddlib/polymake) para `n>3`
- [ ] (*) Mais soluções/sets (conforme necessidade)
- [ ] (*) Paralelização: implementar via `concurrent.futures` (process) em tarefas naturalmente independentes (permutações, coalizões, amostragem), com controle por `max_workers`
