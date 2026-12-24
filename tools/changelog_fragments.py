"""Validate per-PR notes and collect them without losing parallel contributions."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import date as calendar_date
from pathlib import Path

_ID = r"[a-z0-9][a-z0-9-]*"
_MARKER = re.compile(rf"<!-- changelog-fragment: ({_ID}) sha256:([0-9a-f]{{64}}) -->")
_UNRELEASED = "## Unreleased\n"


def render_changelog(changelog: str, fragments: Mapping[str, str], *, date: str) -> str:
    """Return collected notes, rejecting malformed or changed historical fragments."""
    if calendar_date.fromisoformat(date).isoformat() != date:
        raise ValueError("date must be YYYY-MM-DD")
    source = changelog.replace("\r\n", "\n")
    if source.splitlines().count(_UNRELEASED.strip()) != 1:
        raise ValueError("CHANGELOG must contain exactly one ## Unreleased heading")
    bodies = {key: _normalise_fragment(key, body) for key, body in fragments.items()}
    collected = _collected_markers(source)
    for key, digest in collected.items():
        if key not in bodies:
            raise ValueError(f"collected fragment is missing: {key}")
        if _digest(bodies[key]) != digest:
            raise ValueError(f"collected fragment changed: {key}; add a correction fragment")
    pending = sorted(bodies.keys() - collected.keys())
    if not pending:
        return changelog
    notes = "\n\n".join(
        f"<!-- changelog-fragment: {key} sha256:{_digest(bodies[key])} -->\n{bodies[key]}"
        for key in pending
    )
    before, after = source.split(_UNRELEASED, 1)
    return (
        before
        + _UNRELEASED
        + f"\n### {date} - Collected changes\n\n{notes}\n\n"
        + after.lstrip("\n")
    )


def validate_changes(changes: Mapping[str, str]) -> None:
    """Require a new immutable fragment except for a CHANGELOG-only collection."""
    notes = {
        path: status
        for path, status in changes.items()
        if path.startswith("changelog.d/") and path != "changelog.d/README.md"
    }
    if any(status != "A" for status in notes.values()):
        raise ValueError("fragment history is immutable; add a correction fragment")
    if changes and set(changes) != {"CHANGELOG.md"} and not notes:
        raise ValueError("each PR needs a new fragment in changelog.d/<id>.md")


def load_fragments(directory: Path) -> dict[str, str]:
    """Read flat UTF-8 notes; reject links, subdirectories and invalid filenames."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("changelog.d must be a real directory")
    result: dict[str, str] = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"fragment must be a regular file: {path.name}")
        if path.name == "README.md":
            continue
        if not re.fullmatch(rf"{_ID}\.md", path.name):
            raise ValueError(f"invalid fragment filename: {path.name}")
        result[path.stem] = path.read_text(encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Validate or render notes; only collect --write changes CHANGELOG.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--base", help="40-character PR base commit SHA")
    collect = commands.add_parser("collect")
    collect.add_argument("--date", required=True, help="YYYY-MM-DD")
    collect.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        notes = load_fragments(root / "changelog.d")
        changelog = root / "CHANGELOG.md"
        if changelog.is_symlink():
            raise ValueError("CHANGELOG.md must not be a symlink")
        original = changelog.read_text(encoding="utf-8")
        rendered = render_changelog(
            original, notes, date=args.date if args.command == "collect" else "2000-01-01"
        )
        if args.command == "validate":
            if args.base:
                validate_changes(_git_changes(root, args.base))
            print(f"Validated {len(notes)} fragment(s).")
        elif args.write:
            if rendered != original:
                changelog.write_text(rendered, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(rendered)
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Changelog error: {exc}", file=sys.stderr)
        return 1
    return 0


def _normalise_fragment(key: str, body: str) -> str:
    text = body.replace("\r\n", "\n").strip()
    if (
        re.fullmatch(_ID, key) is None
        or not text.startswith("- ")
        or re.search(r"^\s*#", text, re.MULTILINE)
        or "changelog-fragment:" in text
    ):
        raise ValueError(f"invalid fragment {key}: use Markdown bullets, without headings/markers")
    return text


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collected_markers(changelog: str) -> dict[str, str]:
    pairs = _MARKER.findall(changelog)
    if len(pairs) != changelog.count("<!-- changelog-fragment:"):
        raise ValueError("malformed collected-fragment marker")
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate collected-fragment marker")
    return dict(pairs)


def _git_changes(root: Path, base: str) -> dict[str, str]:
    if re.fullmatch(r"[0-9a-f]{40}", base) is None:
        raise ValueError("base must be a 40-character commit SHA")
    output = subprocess.run(
        ["git", "diff", "--name-status", "--no-renames", "-z", f"{base}...HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    fields = output.rstrip("\0").split("\0") if output else []
    return {fields[i + 1]: fields[i] for i in range(0, len(fields), 2)}


if __name__ == "__main__":
    raise SystemExit(main())
