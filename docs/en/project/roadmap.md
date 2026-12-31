# Roadmap

This page tracks what has been done and what is planned for the project. Items marked with `(*)` are optional or left for later.

## 1. Reliable results

- [x] Run `pytest` and `mypy` on Windows and Linux in CI
- [x] Test the modules with low coverage against examples from the literature and known properties: game generators, transforms, geometry, bargaining set, diagnostics and plots
- [x] Speed up the vertices of the core and of the other sets from 6 players on

## 2. API stability

- [x] Define what is public and stable, and the canonical imports
- [x] Review the numerical tolerances and document the `tol` parameter and its limits
- [x] Make error messages consistent, including those about optional extras
- [x] Review the JSON format, with its schemas and examples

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

## Becoming a reference

tucoopy does not aim to be the fastest library: [Other libraries](other_libraries.md) says when another one is a better choice. The goal is to be the best one for **studying, teaching and researching** cooperative games, with results that anyone can check and understand. Sections 5 to 9 describe this plan, in order of priority.

## 5. Results that can be checked

- [x] Check whether an allocation is the nucleolus, by Kohlberg's criterion, and show how to improve it when it is not
- [x] Compute the nucleolus and the prenucleolus in fractions, without rounding errors
- [x] Compare the results with coopgame, an independent library, in CI
- [ ] Compare with the R packages CoopGame and TUGLab, using results stored in the repository
- [ ] Compute the vertices of the core and the Shapley value in fractions

## 6. More solutions

- [x] Per-capita, proportional and disruption nucleolus
- [x] Games with unknown values: limits, Shapley value and stability
- [ ] Games with several scenarios, with or without probabilities
- [ ] Core-centre
- [ ] Games with coalition structures (Aumann-Drèze value)
- [ ] Test for totally balanced games
- [ ] Sequencing and museum pass games

## 7. Learning by seeing

- [ ] Show the nucleolus step by step in the theory pages, with [tucoopjs](https://github.com/brennobarbosa/tucoopjs)
- [ ] Show the Shapley value as the arrival of the players, one by one
- [ ] Show the core of a game with unknown values, and how it changes as they are revealed
- [ ] Draw games with 4 players in 3D
- [ ] Add case studies solved from start to finish, with real data

## 8. Performance

A table for 16 players has 65,535 values, and nobody fills it in by hand: large games come from a rule, such as weights and a quota, or debts and an estate. The priority is to compute from these data, without going through all coalitions.

- [x] Airport game: Shapley value and nucleolus from the costs
- [x] Bankruptcy game: Shapley value and nucleolus from the claims and the estate
- [x] Games described by rules, such as networks: Shapley value from the rules
- [x] Distribution networks with the shape of a tree: Shapley value and nucleolus from the cost of each section
- [ ] Study other games with structure: assignment, nucleolus of weighted voting
- [ ] Speed up the Shapley value with NumPy
- [ ] Compute the nucleolus without generating all constraints at once
- [ ] (*) Integrate a polyhedron library, such as cddlib, if the Python implementation is not enough

## 9. Being found and cited

- [ ] Release version 0.3.0
- [ ] Add a `CITATION.cff` file, with how to cite the library
- [ ] Submit a paper to a scientific software journal, such as the *Journal of Open Source Software*
