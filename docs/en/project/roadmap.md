# Roadmap

This page tracks what has been done and what is planned for the project. Items marked with `(*)` are optional or left for later.

## 1. Reliable results

- [x] Run `pytest` and `mypy` on Windows and Linux in CI
- [x] Test the modules with low coverage against examples from the literature and known properties: game generators, transforms, geometry, bargaining set, diagnostics and plots
- [x] Speed up the vertices of the core and of the other sets from 6 players on

## 2. API stability

- [ ] Define what is public and stable, and the canonical imports
- [ ] Review the numerical tolerances and document the `tol` parameter and its limits
- [ ] Make error messages consistent, including those about optional extras
- [ ] Review the JSON format, with its schemas and examples

## 3. Documentation

- [x] Translate the documentation to English
- [x] Review the theory pages and guides in Portuguese
- [x] Translate the API reference to Portuguese
- [x] Build the site, in English and Portuguese, in CI
- [x] Run the examples of the API reference as tests
- [ ] Extend the examples page with shorter, representative cases

## 4. Packaging

- [x] Review `pyproject.toml`: extras, classifiers and Python versions
- [x] Review `CHANGELOG.md`
- [x] Document the release steps: see [Contributing](contributions.md#releasing)
- [ ] Shorten the README

## 5. Later

- [ ] (*) Add other solutions and sets, as needed
- [ ] (*) Integrate a polyhedron library, such as cddlib, if the Python implementation is not enough
