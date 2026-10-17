"""Safe file names and paths built from manifest fields.

Manifest rows name files (``<image_id>.png`` clean sources, ``<subset>/<corruption>/s<k>/<image_id>.jpg``
shards). A crafted manifest must not point outside its folder: an absolute path, a ``..`` segment or,
on Windows, a ``\\\\server\\share`` path (which makes the OS open an SMB connection and send the user's
NTLM credentials). Manifest names may therefore use letters, digits, ``.``, ``_`` and ``-`` only, and
relative paths are joined segment by segment and checked to stay under their root. Every name in the
released manifests already has this form.
"""

from __future__ import annotations

import re
from pathlib import Path

_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")


def check_safe_name(value: object, what: str = "name") -> str:
    """Return ``value`` if it is a safe single file-name part; raise ``ValueError`` otherwise."""
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"unsafe {what} {value!r}: only letters, digits, '.', '_' and '-' are allowed")
    return value


def safe_join(root: Path, rel: str) -> Path:
    """``root`` joined with the ``/``-separated relative path ``rel``; raise ``ValueError`` when any
    segment is not a safe name. A safe segment has no separator, drive, colon or ``..``, so the
    joined path always stays under ``root`` (a lexical check: no filesystem call per row)."""
    if not isinstance(rel, str) or not rel:
        raise ValueError(f"unsafe relative path {rel!r}")
    parts = rel.split("/")
    for part in parts:
        check_safe_name(part, f"path segment of {rel!r}")
    return Path(root).joinpath(*parts)
