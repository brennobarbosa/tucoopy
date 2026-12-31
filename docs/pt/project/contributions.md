<!--
Este guia é curto por design. A documentação de teoria/API vive em outras páginas.
-->

# Contribuições

Este documento descreve um fluxo simples para contribuir com o `tucoopy`.

## Setup (dev)

Recomendado: criar um ambiente virtual na raiz do repositório e instalar o pacote em modo editável.

```bash
python -m venv .venv
```

Ative o ambiente e instale com extras:

```bash
pip install -e ".[dev,docs]"
```

Extras opcionais:

- `lp`: `pip install -e ".[lp]"` (SciPy; habilita métodos baseados em LP)
- `lp_alt`: `pip install -e ".[lp_alt]"` (PuLP; fallback)
- `fast`: `pip install -e ".[fast]"` (NumPy; speedups)
- `viz`: `pip install -e ".[viz]"` (Matplotlib; visualização estática)

## Rodar checks locais

### Testes

```bash
pytest -q
```

### Type checking

```bash
mypy src/tucoopy
```

### Docs (MkDocs)

Build da documentação em português:

```bash
mkdocs build -f mkdocs.pt.yml --dirty
```

Build da documentação em inglês:

```bash
mkdocs build -f mkdocs.yml --dirty
```

## Regras de qualidade (projeto)

- Evitar duplicação: manter um “source of truth” por conceito/módulo.
- Não usar shims/aliases para “compatibilidade”: prefira imports canônicos.
- Preferir docstrings em **Numpy style** (é o estilo configurado no mkdocstrings).

## Windows/OneDrive

O OneDrive pode bloquear a escrita em `__pycache__` durante a sincronização. Prefira clonar fora da pasta sincronizada. Se não for possível, defina `PYTHONDONTWRITEBYTECODE=1` no ambiente.

## Pull requests

Antes de abrir PR:

- rode `pytest` e `mypy`;
- valide `mkdocs build` (EN/PT) se mexer em docs/docstrings;
- descreva impacto de API e mudanças em extras/dependências opcionais quando aplicável.

## Lançar uma versão

1. Em um pull request, altere `version` no `pyproject.toml` e mova os itens de *Unreleased* do `CHANGELOG.md` para uma seção da nova versão.
2. Depois do merge, se quiser, rode o workflow `publish` manualmente no GitHub: ele testa e monta o pacote sem publicar.
3. Crie a tag no commit do merge e envie:

    ```bash
    git tag v0.2.0
    git push origin v0.2.0
    ```

A tag dispara o workflow `publish`, que confere se ela corresponde à versão, roda todos os testes e só então publica no PyPI. Uma versão publicada no PyPI não pode ser substituída: um erro exige um novo número de versão.
