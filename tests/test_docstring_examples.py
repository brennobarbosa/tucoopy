"""The examples shown in the API reference must run and print what they say."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import tucoopy

MODULES = sorted(m.name for m in pkgutil.walk_packages(tucoopy.__path__, "tucoopy."))


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name: str) -> None:
    for extra in ("numpy", "highspy", "matplotlib"):
        pytest.importorskip(extra)
    result = doctest.testmod(importlib.import_module(name), optionflags=doctest.ELLIPSIS)
    assert result.failed == 0
