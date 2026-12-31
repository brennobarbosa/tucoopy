"""
# Bundled JSON Schema helpers.

This module loads JSON Schemas bundled with the package under
``tucoopy.io.schemas`` and exposes small helpers to:

- return schema dicts (for validation tooling), and
- write schema files to disk (for editors/CI).

Examples
--------
>>> from tucoopy.io.schema import animation_spec_schema
>>> schema = animation_spec_schema()
>>> isinstance(schema, dict)
True
"""
from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path
from typing import Any

from ..base.exceptions import InvalidParameterError, InvalidSpecError


SCHEMA_VERSION: str = "0.2.0"
"""Version of the animation spec format that this package writes."""


def check_schema_version(version: Any) -> None:
    """
    Raise an error if a spec was written in a version of the format this package cannot read.

    A spec can be read if it has the same major version as `SCHEMA_VERSION` and a minor
    version that is not newer.

    Parameters
    ----------
    version
        Value of the `schema_version` field.

    Raises
    ------
    InvalidSpecError
        If the version is malformed or not supported.

    Examples
    --------
    >>> from tucoopy.io import check_schema_version
    >>> check_schema_version("0.1.0")
    >>> check_schema_version("1.0.0")
    Traceback (most recent call last):
    ...
    tucoopy.base.exceptions.InvalidSpecError: schema_version 1.0.0 is not supported (this version reads up to 0.2)
    """
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+(\.[0-9]+)?", version):
        raise InvalidSpecError(f"schema_version must look like {SCHEMA_VERSION!r} (got {version!r})")
    major, minor = (int(k) for k in version.split(".")[:2])
    own_major, own_minor = (int(k) for k in SCHEMA_VERSION.split(".")[:2])
    if major != own_major or minor > own_minor:
        raise InvalidSpecError(
            f"schema_version {version} is not supported (this version reads up to {own_major}.{own_minor})"
        )


def _load_schema(filename: str) -> dict[str, Any]:
    root = resources.files("tucoopy.io").joinpath("schemas")
    with root.joinpath(filename).open("rb") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise InvalidSpecError(f"Schema file must contain a JSON object: {filename}")
    return data


def animation_spec_schema() -> dict[str, Any]:
    """
    Return the JSON Schema for the tucoopy animation spec.
    """
    return _load_schema("tucoop-animation.schema.json")


def game_schema() -> dict[str, Any]:
    """
    Return the JSON Schema for `tucoopy.io.game_to_wire_dict` output.
    """
    return _load_schema("tucoop-game.schema.json")


def write_schema(
    path: str | Path,
    *,
    which: str = "animation_spec",
    indent: int = 2,
) -> None:
    """
    Write a bundled schema JSON file to disk.

    Parameters
    ----------
    path
        Output path for the schema JSON.
    which
        "animation_spec" or "game".
    """
    which = str(which).strip().lower()
    if which == "animation_spec":
        data = animation_spec_schema()
    elif which == "game":
        data = game_schema()
    else:
        raise InvalidParameterError("which must be 'animation_spec' or 'game'")

    Path(path).write_text(json.dumps(data, indent=indent), encoding="utf-8")


__all__ = ["SCHEMA_VERSION", "check_schema_version", "animation_spec_schema", "game_schema", "write_schema"]
