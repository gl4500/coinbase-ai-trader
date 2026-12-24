"""Changelog collection preserves independent contributions and their identity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "changelog_fragments.py"
_SPEC = importlib.util.spec_from_file_location("changelog_fragments", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
fragments = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fragments)

_CHANGELOG = "# Changes\n\n## Unreleased\n\n### Older notes\n\n- Preserve this.\n"


def test_collect_two_parallel_contributions_once_in_stable_order() -> None:
    notes = {"pr-202": "- Second change.\n", "pr-201": "- First change.\n"}
    result = fragments.render_changelog(_CHANGELOG, notes, date="2026-12-24")
    assert result.index("- First change.") < result.index("- Second change.")
    assert result.endswith("### Older notes\n\n- Preserve this.\n")
    assert fragments.render_changelog(result, notes, date="2026-12-25") == result


def test_line_endings_do_not_change_collected_identity() -> None:
    result = fragments.render_changelog(_CHANGELOG, {"pr-1": "- A change.\r\n"}, date="2026-12-24")
    assert (
        fragments.render_changelog(result, {"pr-1": "- A change.\n"}, date="2026-12-24") == result
    )


def test_collected_fragment_cannot_be_silently_changed() -> None:
    result = fragments.render_changelog(_CHANGELOG, {"pr-1": "- Original.\n"}, date="2026-12-24")
    with pytest.raises(ValueError, match="changed"):
        fragments.render_changelog(result, {"pr-1": "- Replacement.\n"}, date="2026-12-24")


@pytest.mark.parametrize("body", ["", "# Release\n", "- Note\n<!-- changelog-fragment: fake -->"])
def test_invalid_fragment_is_rejected(body: str) -> None:
    with pytest.raises(ValueError):
        fragments.render_changelog(_CHANGELOG, {"pr-1": body}, date="2026-12-24")


def test_missing_collected_fragment_is_rejected() -> None:
    result = fragments.render_changelog(_CHANGELOG, {"pr-1": "- Original.\n"}, date="2026-12-24")
    with pytest.raises(ValueError, match="missing"):
        fragments.render_changelog(result, {}, date="2026-12-24")


def test_new_code_requires_added_fragment_but_collection_does_not() -> None:
    with pytest.raises(ValueError, match="new fragment"):
        fragments.validate_changes({"backend/example.py": "M"})
    fragments.validate_changes({"CHANGELOG.md": "M"})
    fragments.validate_changes({"backend/example.py": "M", "changelog.d/pr-1.md": "A"})


def test_fragment_history_is_immutable() -> None:
    with pytest.raises(ValueError, match="immutable"):
        fragments.validate_changes({"changelog.d/pr-1.md": "M"})


@pytest.mark.parametrize("date", ["20261224", "2026-02-30", "tomorrow"])
def test_invalid_collection_date(date: str) -> None:
    with pytest.raises(ValueError):
        fragments.render_changelog(_CHANGELOG, {"pr-1": "- Note."}, date=date)


def test_cli_preview_and_validation_never_write(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(fragments, "load_fragments", lambda _: {"pr-1": "- Note."})
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: _CHANGELOG)
    monkeypatch.setattr(Path, "is_symlink", lambda _: False)
    write = Mock()
    monkeypatch.setattr(Path, "write_text", write)
    assert fragments.main(["collect", "--date", "2026-12-24"]) == 0
    assert "- Note." in capsys.readouterr().out
    assert fragments.main(["validate"]) == 0
    write.assert_not_called()


def test_cli_invalid_notes_fail_before_any_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fragments, "load_fragments", lambda _: {"pr-1": "# Invalid"})
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: _CHANGELOG)
    monkeypatch.setattr(Path, "is_symlink", lambda _: False)
    write = Mock()
    monkeypatch.setattr(Path, "write_text", write)
    assert fragments.main(["collect", "--date", "2026-12-24", "--write"]) == 1
    write.assert_not_called()


def test_cli_explicit_write_only_updates_changelog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fragments, "load_fragments", lambda _: {"pr-1": "- Note."})
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: _CHANGELOG)
    monkeypatch.setattr(Path, "is_symlink", lambda _: False)
    calls: list[tuple[Path, str]] = []

    def write(path: Path, text: str, **kwargs: object) -> None:
        calls.append((path, text))

    monkeypatch.setattr(Path, "write_text", write)
    assert fragments.main(["collect", "--date", "2026-12-24", "--write"]) == 0
    assert len(calls) == 1
    assert calls[0][0].name == "CHANGELOG.md"
    assert "- Note." in calls[0][1]


def test_cli_base_check_rejects_missing_note(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fragments, "load_fragments", lambda _: {})
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: _CHANGELOG)
    monkeypatch.setattr(Path, "is_symlink", lambda _: False)
    monkeypatch.setattr(fragments, "_git_changes", lambda *a: {"AGENTS.md": "M"})
    assert fragments.main(["validate", "--base", "a" * 40]) == 1


def test_duplicate_collection_marker_is_rejected() -> None:
    result = fragments.render_changelog(_CHANGELOG, {"pr-1": "- Original."}, date="2026-12-24")
    marker = next(line for line in result.splitlines() if "changelog-fragment:" in line)
    with pytest.raises(ValueError, match="duplicate"):
        fragments.render_changelog(result + marker, {"pr-1": "- Original."}, date="2026-12-24")
