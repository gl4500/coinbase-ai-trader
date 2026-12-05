"""Durable file primitives: exclusive create and atomic replace, both fsynced before returning."""

from __future__ import annotations

import os
from pathlib import Path

_EXCL = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)


def exclusive_write(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data`` and fsync it. Raises FileExistsError if it already exists.

    Parent directories are created. The file is never truncated or replaced.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, _EXCL, 0o644)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_replace(path: Path, data: bytes) -> None:
    """Write ``data`` to a temp file, fsync it, then rename it over ``path``."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _write_all(fd: int, data: bytes) -> None:
    """os.write until every byte is written."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]
