"""Keep the documentation runnable and in sync with the public API."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
CODE = re.compile(r"^```(?:py|python)\n(.*?)^```", re.S | re.M)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


PAGES = sorted(p for p in DOCS.rglob("*.md") if "reference" not in p.relative_to(DOCS).parts)


def _id(path: Path) -> str:
    return path.relative_to(DOCS).as_posix()


@pytest.mark.parametrize("page", [p for p in PAGES if CODE.search(_read(p))], ids=_id)
def test_code_blocks_run(page: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("highspy")
    namespace: dict[str, object] = {}
    # Later blocks of a page may build on the earlier ones.
    for block in CODE.findall(_read(page)):
        exec(compile(block, str(page), "exec"), namespace)


@pytest.mark.parametrize("page", PAGES, ids=_id)
def test_commands_in_formulas_have_one_backslash(page: Path) -> None:
    # KaTeX reads "\\\\subseteq" as a line break and the word "subseteq", without any error.
    text = re.sub(r"^```.*?^```", "", _read(page), flags=re.S | re.M)
    assert re.findall(r"\\\\[a-zA-Z{}]\w*", text) == []


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_api_map_lists_only_existing_names(lang: str) -> None:
    text = _read(DOCS / lang / "library" / "api.md")
    sections = re.split(r"^### `(tucoopy\.\w+)`$", text, flags=re.M)[1:]
    assert sections
    for module_name, body in zip(sections[::2], sections[1::2]):
        if module_name == "tucoopy.viz":
            pytest.importorskip("matplotlib")
        module = importlib.import_module(module_name)
        for name in re.findall(r"`([\w.]+)`", body):
            if name.startswith("tucoopy."):
                owner, _, attr = name.rpartition(".")
                assert hasattr(importlib.import_module(owner), attr) or importlib.import_module(name), name
            else:
                assert hasattr(module, name), f"{module_name}.{name}"


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_api_map_lists_every_public_name(lang: str) -> None:
    text = _read(DOCS / lang / "library" / "api.md")
    sections = re.split(r"^### `(tucoopy\.\w+)`$", text, flags=re.M)[1:]
    for module_name, body in zip(sections[::2], sections[1::2]):
        if module_name == "tucoopy.viz":
            pytest.importorskip("matplotlib")
        listed = set(re.findall(r"`(\w+)`", body))
        assert set(importlib.import_module(module_name).__all__) <= listed, module_name


@pytest.mark.parametrize("page", PAGES, ids=_id)
def test_relative_links_exist(page: Path) -> None:
    body = re.sub(r"^```.*?^```", "", _read(page), flags=re.S | re.M)
    for target in re.findall(r"\]\(([^)#\s]+)[^)]*\)", body):
        if "://" not in target and not target.startswith("mailto:"):
            assert (page.parent / target).exists(), target


def test_both_languages_have_the_same_pages() -> None:
    en, pt = ({p.relative_to(DOCS / lang).as_posix() for p in (DOCS / lang).rglob("*.md")} for lang in ("en", "pt"))
    assert en == pt
