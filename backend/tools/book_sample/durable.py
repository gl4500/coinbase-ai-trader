"""Durable file primitives: exclusive create and atomic replace, both fsynced before returning."""

from __future__ import annotations

import os
from pathlib import Path

TMP_SUFFIX = ".tmp"


def exclusive_write(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data``, complete or not at all. Raises FileExistsError if it exists.

    The bytes go to a fsynced temp file that is hard-linked to ``path``; the link fails if ``path``
    exists, so the file is never truncated or replaced. A crash before the link leaves only the temp
    file, whose bytes recovery keeps in ``recovery/`` (``runner``). Parent directories are created.
    """
    if not _link_new(path, data):
        raise FileExistsError(str(path))


def publish_new(path: Path, data: bytes) -> bool:
    """Publish ``data`` at ``path`` without replace (§4). True if published or already identical.

    False means a different file is already there (a collision).
    """
    return _link_new(path, data) or path.read_bytes() == data


def _link_new(path: Path, data: bytes) -> bool:
    """Write ``data`` to ``path`` via temp file and link. False if ``path`` already exists.

    The temp file is removed after a successful link or a collision. On any other failure it is
    left, exactly as a killed process would leave it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return False
    tmp = path.with_name(path.name + TMP_SUFFIX)
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(str(tmp), str(path))
    except FileExistsError:
        tmp.unlink()
        return False
    tmp.unlink()
    return True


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
