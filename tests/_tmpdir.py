"""Workspace temp-dir helper for offline media-memory tests.

Python 3.14's Windows ``tempfile.mkdtemp()`` applies a mode-0700 DACL that
this sandboxed interpreter cannot traverse (``store_caption_test.py`` already
documents the same issue). A plain ``mkdir`` under the workspace ``tmp/``
inherits the workspace ACL and is unique via ``secrets.token_hex``.
"""

from __future__ import annotations

import secrets
from pathlib import Path


def make_temp_dir(prefix: str, parent: Path) -> Path:
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / f"{prefix}{secrets.token_hex(6)}"
    path.mkdir(parents=False, exist_ok=False)
    return path
