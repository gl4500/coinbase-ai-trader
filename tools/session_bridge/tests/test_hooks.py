import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from session_bridge.hooks import handle_hook, in_scope
from session_bridge.store import Store

ROOT = Path(r"C:\Users\gl450\polymarket_app")
HOME = Path(r"C:\Users\gl450")


class InScopeTests(unittest.TestCase):
    def test_root_descendant_and_in_root_worktrees_are_in_scope(self) -> None:
        self.assertTrue(in_scope(str(ROOT), ROOT))
        self.assertTrue(in_scope(str(ROOT / "backend"), ROOT))
        self.assertTrue(in_scope(str(ROOT / ".claude/worktrees/x/backend"), ROOT))
        self.assertTrue(in_scope(str(ROOT / ".codex/worktrees/y"), ROOT))

    def test_bare_home_is_out_of_scope(self) -> None:
        # SWCFG-D1 option A: home-cwd lanes (ta-*, rules-*) must not get PM notices.
        for cwd in (str(HOME), "C:\\USERS\\GL450\\", "c:/users/gl450", "\\\\?\\C:\\Users\\gl450"):
            self.assertFalse(in_scope(cwd, ROOT), cwd)

    def test_linked_worktree_outside_root_is_out_of_scope(self) -> None:
        self.assertFalse(in_scope(str(HOME / "polymarket_app-wt"), ROOT))
        self.assertFalse(in_scope(str(HOME / ".codex/worktrees/abc/polymarket_app"), ROOT))

    def test_other_projects_and_home_subdirs_are_out_of_scope(self):
        self.assertFalse(in_scope(str(HOME / "trading_app"), ROOT))
        self.assertFalse(in_scope(str(HOME / "grain-marketing"), ROOT))
        self.assertFalse(in_scope(str(HOME / "polymarket_app_old"), ROOT))

    def test_in_scope_normalizes_case_and_separators(self):
        self.assertTrue(in_scope("c:/users/gl450/polymarket_app/backend/", ROOT))
        self.assertTrue(in_scope("C:\\USERS\\GL450\\POLYMARKET_APP\\", ROOT))

    def test_relative_or_empty_cwd_is_out_of_scope(self):
        for cwd in ("temporary", "", "."):
            self.assertFalse(in_scope(cwd, ROOT))

    def test_extended_length_drive_paths_are_normalized(self):
        self.assertTrue(in_scope("\\\\?\\C:\\Users\\gl450\\polymarket_app", ROOT))
        self.assertTrue(in_scope("\\\\?\\c:\\users\\gl450\\polymarket_app\\backend", ROOT))
        self.assertFalse(in_scope("\\\\?\\C:\\Users\\gl450", ROOT))
        self.assertFalse(in_scope("\\\\?\\C:\\Users\\gl450\\trading_app", ROOT))

    def test_extended_length_unc_paths_are_normalized(self):
        unc_root = Path(r"\\server\share\polymarket_app")
        self.assertTrue(in_scope("\\\\?\\UNC\\server\\share\\polymarket_app\\backend", unc_root))
        self.assertFalse(in_scope("\\\\?\\UNC\\server\\share\\other", unc_root))

    def test_extended_length_root_operand_is_normalized(self) -> None:
        # Codex P104-CH01: root comes from Path(launcher).resolve(), which keeps a \\?\ prefix.
        ext_root = Path("\\\\?\\C:\\Users\\gl450\\polymarket_app")
        self.assertTrue(in_scope("C:\\Users\\gl450\\polymarket_app\\backend", ext_root))
        self.assertFalse(in_scope("C:\\Users\\gl450", ext_root))
        self.assertTrue(in_scope("\\\\?\\C:\\Users\\gl450\\polymarket_app", ext_root))
        self.assertFalse(in_scope("C:\\Users\\gl450\\polymarket_app_old", ext_root))
        self.assertFalse(in_scope("C:\\Users\\gl450\\trading_app", ext_root))

    def test_extended_length_unc_root_operand_is_normalized(self):
        ext_unc_root = Path("\\\\?\\UNC\\server\\share\\polymarket_app")
        self.assertTrue(in_scope("\\\\server\\share\\polymarket_app\\backend", ext_unc_root))
        self.assertFalse(in_scope("\\\\server\\share\\other", ext_unc_root))

    def test_device_namespace_root_never_matches(self) -> None:
        dev_root = Path("\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\Users\\gl450\\polymarket_app")
        self.assertFalse(in_scope("C:\\Users\\gl450\\polymarket_app", dev_root))
        self.assertFalse(in_scope("C:\\Users\\gl450", ROOT))
        self.assertTrue(in_scope("C:\\Users\\gl450\\polymarket_app", ROOT))

    def test_device_namespace_paths_are_rejected(self):
        for cwd in (
            "\\\\.\\C:\\Users\\gl450\\polymarket_app",
            "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\Users\\gl450\\polymarket_app",
            "\\\\?\\Volume{01234567-89ab-cdef-0123-456789abcdef}\\Users\\gl450\\polymarket_app",
            "//./C:/Users/gl450/polymarket_app",
        ):
            self.assertFalse(in_scope(cwd, ROOT), cwd)


class HandleHookScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "mail.sqlite3"
        Store(self.db, "codex").send("claude", "hello", "k1")

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, cwd):
        event = {"hook_event_name": "PostToolUse", "session_id": "s1", "cwd": cwd}
        out = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(json.dumps(event))), redirect_stdout(out):
            handle_hook(self.db, "claude", ROOT / "tools/session_bridge/bridge.py", root=ROOT)
        return out.getvalue()

    def test_out_of_scope_session_gets_nothing_and_is_not_registered(self):
        self.assertEqual(self._run(str(HOME / "trading_app")), "")
        with Store(self.db, "claude").connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 0)

    def test_in_scope_session_gets_notice(self):
        out = self._run(str(ROOT))
        self.assertIn("hello", json.loads(out)["hookSpecificOutput"]["additionalContext"])

    def test_bare_home_session_gets_nothing_and_never_reaches_store_notice(self) -> None:
        # handle_hook swallows exceptions, so record calls instead of raising from the mock.
        with mock.patch.object(Store, "notice", return_value=[]) as notice:
            self.assertEqual(self._run(str(HOME)), "")
        notice.assert_not_called()
        with Store(self.db, "claude").connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 0)

    def test_notice_tells_other_project_sessions_not_to_ack(self):
        context = json.loads(self._run(str(ROOT)))["hookSpecificOutput"]["additionalContext"]
        self.assertIn("not working on polymarket_app", context)
