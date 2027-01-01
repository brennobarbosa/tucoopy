"""
Let the reader run the Python examples of the theory pages.

The script of tucoopjs adds the buttons to pages that have an element with `data-python`. This hook of MkDocs puts the
element before the first example of each page, and the source code of tucoopy in the site, as `python/tucoopy.zip`. So
the examples always run the version that the site documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = Path(__file__).resolve().parents[2] / "src"
ARCHIVE = "python/tucoopy.zip"
EXAMPLE = "\n```python\n"


def on_page_markdown(markdown: str, page: Any, config: dict[str, Any], **_: Any) -> str:
    """Called by MkDocs with the text of each page."""
    if not page.file.src_uri.startswith("theory/"):
        return markdown
    address = urlparse(config["site_url"]).path + ARCHIVE
    marker = f'\n<div data-python data-packages="highspy" data-archive="{address}"></div>\n'
    return markdown.replace(EXAMPLE, marker + EXAMPLE, 1)


def on_post_build(config: dict[str, Any]) -> None:
    """Called by MkDocs when the pages are ready."""
    target = Path(config["site_dir"]) / ARCHIVE
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for file in sorted((SOURCE / "tucoopy").rglob("*")):
            if file.suffix in {".py", ".json"}:
                archive.write(file, file.relative_to(SOURCE))
