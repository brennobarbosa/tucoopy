# Como contribuir

Esta página descreve como preparar o ambiente, verificar suas alterações e enviá-las ao projeto.

## Preparar o ambiente

Recomendamos criar um ambiente virtual na raiz do repositório:

```bash
python -m venv .venv
```

Depois de ativá-lo, instale o pacote em modo editável, com as ferramentas de desenvolvimento e de documentação:

```bash
pip install -e ".[dev,docs]"
```

Se for trabalhar em partes que usam dependências opcionais, instale também os extras correspondentes:

- `lp`: `pip install -e ".[lp]"`, para programação linear com SciPy
- `lp_alt`: `pip install -e ".[lp_alt]"`, para programação linear com PuLP
- `fast`: `pip install -e ".[fast]"`, para as rotinas que usam NumPy
- `viz`: `pip install -e ".[viz]"`, para os gráficos com Matplotlib

## Verificar as alterações

### Testes

```bash
pytest -q
```

### Tipos

```bash
mypy src/tucoopy
```

### Documentação

A documentação em português e a documentação em inglês são geradas separadamente:

```bash
mkdocs build -f mkdocs.pt.yml --strict
mkdocs build -f mkdocs.yml --strict
```

## Traduzir a referência da API

As docstrings são escritas em inglês, no **estilo NumPy**, e a referência em português é montada a partir delas com as traduções do arquivo `docs/locale/pt_BR.po`. Sempre que você acrescentar ou alterar uma docstring, atualize esse arquivo:

```bash
python docs/_ext/docstring_i18n.py
```

O comando inclui os textos novos com a tradução em branco. Preencha o campo `msgstr` de cada um, mantendo iguais ao original as fórmulas e os trechos de código. Se faltar alguma tradução, um teste falha e informa qual é o texto.

## Regras do projeto

- Cada conceito deve estar implementado em um único lugar. Evite duplicar código.
- Não crie apelidos nem módulos intermediários para manter nomes antigos, como explica a [política de depreciação](deprecation.md).
- Escreva as docstrings no estilo NumPy, que é o formato lido pelo gerador da documentação.

## Windows e OneDrive

O OneDrive pode bloquear a escrita em `__pycache__` enquanto sincroniza os arquivos. O melhor é manter o repositório fora da pasta sincronizada. Se isso não for possível, defina `PYTHONDONTWRITEBYTECODE=1` no ambiente.

## Abrir um pull request

Antes de abrir um pull request:

- execute `pytest` e `mypy`;
- se você alterou a documentação ou as docstrings, gere as duas versões do site com `mkdocs build`;
- descreva o efeito das mudanças na API e nas dependências opcionais, se houver.

## Lançar uma versão

1. Em um pull request, altere `version` no `pyproject.toml` e mova os itens de *Unreleased* do `CHANGELOG.md` para uma seção com o número da nova versão.
2. Depois do merge, se quiser, execute manualmente o workflow `publish` no GitHub. Ele testa e monta o pacote sem publicá-lo.
3. Crie a tag no commit do merge e envie-a:

    ```bash
    git tag v0.2.0
    git push origin v0.2.0
    ```

A tag inicia o workflow `publish`, que confere se ela corresponde à versão do pacote, executa todos os testes e só então publica no PyPI. Uma versão publicada não pode ser substituída, de modo que a correção de um erro exige um novo número de versão.
