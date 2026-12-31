<!--
This guide is short by design. Theory/API docs live on other pages.
-->

# Contributing

This document describes a simple workflow for contributing to `tucoopy`.

## Setup (dev)

Recommended: create a virtual environment at the repo root and install the package in editable mode.

```bash
python -m venv .venv
```

Activate the environment and install with dev/docs extras:

```bash
pip install -e ".[dev,docs]"
```

Optional extras:

- `lp`: `pip install -e ".[lp]"` (SciPy; enables LP-based methods)
- `lp_alt`: `pip install -e ".[lp_alt]"` (PuLP; fallback)
- `fast`: `pip install -e ".[fast]"` (NumPy; speedups)
- `viz`: `pip install -e ".[viz]"` (Matplotlib; static visualization)

## Running local checks

### Tests

```bash
pytest -q
```

### Type checking

```bash
mypy src/tucoopy
```

### Docs (MkDocs)

Build the Portuguese docs:

```bash
mkdocs build -f mkdocs.pt.yml --dirty
```

Build the English docs:

```bash
mkdocs build -f mkdocs.yml --dirty
```

## Quality rules (project)

- Avoid duplication: keep one source of truth per concept/module.
- Avoid shims/aliases for "compatibility": prefer canonical imports.
- Prefer docstrings in **NumPy style** (as configured in mkdocstrings).

## Windows/OneDrive

OneDrive may block writes to `__pycache__` while it syncs. Prefer cloning outside the synced folder. If that is not possible, set `PYTHONDONTWRITEBYTECODE=1` in your environment.

## Pull requests

Before opening a PR:

- run `pytest` and `mypy`;
- validate `mkdocs build` (EN/PT) if you touched docs/docstrings;
- describe API impact and changes to optional extras/dependencies when applicable.

## Releasing

1. In a pull request, set `version` in `pyproject.toml` and move the *Unreleased* entries of `CHANGELOG.md` to a section for the new version.
2. After merging, optionally run the `publish` workflow by hand on GitHub: it tests and builds the package without publishing it.
3. Tag the merge commit and push the tag:

    ```bash
    git tag v0.2.0
    git push origin v0.2.0
    ```

The tag starts the `publish` workflow, which checks that the tag matches the version, runs all tests, and only then publishes to PyPI. A version published on PyPI cannot be replaced: a mistake requires a new version number.
