"""
Put the source code of tucoopy in the site, as `python/tucoopy.zip`.

The examples that run in the browser load this file, so they always use the version that the site documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = Path(__file__).resolve().parents[2] / "src"


def on_post_build(config: dict[str, Any]) -> None:
    """Called by MkDocs when the pages are ready."""
    target = Path(config["site_dir"]) / "python" / "tucoopy.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for file in sorted((SOURCE / "tucoopy").rglob("*")):
            if file.suffix in {".py", ".json"}:
                archive.write(file, file.relative_to(SOURCE))
