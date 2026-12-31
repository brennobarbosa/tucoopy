"""
Translate docstrings when the Portuguese site is built.

The source code keeps its docstrings in English. This griffe extension replaces each
paragraph, list item and parameter description by its translation in a gettext
catalog (`docs/locale/pt_BR.po`). Text without a translation stays in English.

Run this file to update the catalog after changing docstrings:

    python docs/_ext/docstring_i18n.py
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import griffe
from babel.messages.catalog import Catalog
from babel.messages.pofile import read_po, write_po

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs" / "locale" / "pt_BR.po"

ITEM_SECTIONS = {"Parameters", "Other Parameters", "Returns", "Yields", "Raises", "Warns", "Attributes", "Methods", "See Also"}
# Sections that griffe parses; the site template translates their titles.
PARSED_SECTIONS = ITEM_SECTIONS - {"Methods", "See Also"} | {"Examples"}
_BULLET = re.compile(r"(\s*)((?:[-*+]|\d+[.)])\s+)(.*)")
_HEADING = re.compile(r"(#+\s+)(.*)")


def translate_docstring(text: str, translate: Callable[[str], str]) -> str:
    """Apply `translate` to every unit of prose, leaving code, formulas and names alone."""
    lines = text.split("\n")
    out: list[str] = []
    unit: list[str] = []
    prefix = ""
    section = ""
    fence = ""  # closing marker of the literal block we are in

    def flush() -> None:
        nonlocal prefix
        if unit:
            out.append(prefix + translate(" ".join(s.strip() for s in unit)))
            unit.clear()
        prefix = ""

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]

        if fence:
            out.append(line)
            if fence in stripped:
                fence = ""
        elif not stripped:
            flush()
            out.append(line)
        elif stripped.startswith("$$") or stripped.startswith("```"):
            flush()
            out.append(line)
            mark = stripped[:2] if stripped.startswith("$$") else "```"
            if stripped.count(mark) == 1:
                fence = mark
        elif stripped.startswith(">>>"):
            flush()
            while i < len(lines) and lines[i].strip():
                out.append(lines[i])
                i += 1
            continue
        elif i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            flush()
            section = stripped
            out += [line if section in PARSED_SECTIONS else indent + translate(section), lines[i + 1]]
            i += 2
            continue
        elif section in ITEM_SECTIONS and not indent:
            flush()
            out.append(line)  # "name : type"
        elif heading := _HEADING.fullmatch(line):
            flush()
            out.append(heading[1] + translate(heading[2]))
        elif bullet := _BULLET.fullmatch(line):
            flush()
            prefix = bullet[1] + bullet[2]
            unit.append(bullet[3])
        else:
            if not unit:
                prefix = indent
            unit.append(line)
        i += 1
    flush()
    return "\n".join(out)


def load_catalog() -> Catalog:
    with CATALOG.open("rb") as f:
        return read_po(f, locale="pt_BR")


class TranslateDocstrings(griffe.Extension):
    """Griffe extension: replace the docstrings of the loaded package."""

    def __init__(self) -> None:
        self.catalog = load_catalog()

    def _translate(self, text: str) -> str:
        message = self.catalog.get(text)
        return str(message.string) if message and message.string and not message.fuzzy else text

    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        if obj.docstring:
            obj.docstring.value = translate_docstring(obj.docstring.value, self._translate)


def documented_units() -> dict[str, list[str]]:
    """Every unit of prose shown in the API reference, with the objects that use it."""
    package = griffe.load("tucoopy", search_paths=[str(ROOT / "src")])
    units: dict[str, list[str]] = {}

    def visit(obj: Any) -> None:
        if obj.is_alias or (obj.name.startswith("_") and not obj.name.startswith("__")):
            return
        if obj.docstring:

            def collect(text: str) -> str:
                units.setdefault(text, []).append(obj.path)
                return text

            translate_docstring(obj.docstring.value, collect)
        if not obj.is_module:
            for member in obj.members.values():
                visit(member)

    for page in sorted((ROOT / "docs" / "pt" / "reference").rglob("*.md")):
        for path in re.findall(r"^::: (\S+)", page.read_text(encoding="utf-8-sig"), re.M):
            target = package[path.removeprefix("tucoopy.")]
            visit(target)
            if target.is_module:
                for member in target.members.values():
                    visit(member)
    return units


def main() -> int:
    old = load_catalog() if CATALOG.exists() else Catalog(locale="pt_BR")
    new = Catalog(locale="pt_BR", project="tucoopy", header_comment="# Portuguese translation of the docstrings.")
    missing = 0
    for text, users in documented_units().items():
        known = old.get(text)
        string = known.string if known else ""
        missing += not string
        new.add(text, string, auto_comments=[users[0]])
    CATALOG.parent.mkdir(exist_ok=True)
    with CATALOG.open("wb") as f:
        write_po(f, new, width=100, omit_header=False)
    print(f"{len(new)} texts, {missing} without translation: {CATALOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
