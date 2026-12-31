"""The Portuguese API reference must cover every docstring shown in the site."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("griffe")
pytest.importorskip("babel")

EXT = Path(__file__).resolve().parents[1] / "docs" / "_ext"
UPDATE = "run `python docs/_ext/docstring_i18n.py` and fill in docs/locale/pt_BR.po"


@pytest.fixture()
def i18n() -> Iterator[object]:
    sys.path.insert(0, str(EXT))
    try:
        import docstring_i18n

        yield docstring_i18n
    finally:
        sys.path.remove(str(EXT))


def _code_and_math(text: str) -> set[str]:
    return set(re.findall(r"``.+?``|`[^`]+`|\$\$.+?\$\$|\$[^$]+\$", text))


def test_every_docstring_is_translated(i18n) -> None:
    catalog = i18n.load_catalog()
    units = i18n.documented_units()
    missing = [t for t in units if not (m := catalog.get(t)) or not m.string or m.fuzzy]
    assert not missing, f"{len(missing)} texts without translation, {UPDATE}: {missing[:5]}"


def test_translations_keep_code_and_formulas(i18n) -> None:
    for message in i18n.load_catalog():
        if message.id and message.string:
            assert _code_and_math(message.id) == _code_and_math(message.string), message.id


def test_translator_leaves_code_and_names_alone(i18n) -> None:
    text = (
        "Title.\n\nSome text\nin two lines.\n\n$$\nx = 1\n$$\n\nParameters\n----------\n"
        "x : int\n    A value.\n\nNotes\n-----\n- One\n  item.\n\nExamples\n--------\n>>> f(1)\n1"
    )
    assert i18n.translate_docstring(text, str.upper) == (
        "TITLE.\n\nSOME TEXT IN TWO LINES.\n\n$$\nx = 1\n$$\n\nParameters\n----------\n"
        "x : int\n    A VALUE.\n\nNOTES\n-----\n- ONE ITEM.\n\nExamples\n--------\n>>> f(1)\n1"
    )


def test_formula_followed_by_a_period_does_not_hide_the_rest(i18n) -> None:
    assert i18n.translate_docstring("$$x = 1$$.\n\nMore text.", str.upper) == "$$x = 1$$.\n\nMORE TEXT."
    assert i18n.translate_docstring("$$\nx = 1\n$$.\n\nMore text.", str.upper) == "$$\nx = 1\n$$.\n\nMORE TEXT."
