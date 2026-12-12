"""§4 planned-slot ledger (MISSED at day close), daily manifests and the run manifest (PROTOCOL_DRAFT_v5).

Fake transport and fake clock only; no network.
"""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.test_book_sample_runner import (
    DAY0,
    SLOTS,
    Crash,
    _fire,
    _make_env,
    _state,
)
from tools.book_sample import runner
from tools.book_sample.ledger import RunNotEnded
from tools.book_sample.runner import Response, close_days, run_firing, seal

DAY1 = SLOTS[96]
END = SLOTS[0] - timedelta(minutes=5) + timedelta(days=14)


@pytest.fixture
def env(tmp_path: Path) -> dict:
    return _make_env(tmp_path)


def _ledger(env: dict, day: str = DAY0) -> dict:
    return json.loads((env["run"] / "ledger" / f"ledger_{day}.json").read_bytes())


def _manifest(env: dict, day: str = DAY0) -> dict:
    return json.loads((env["run"] / "manifests" / f"MANIFEST_{day}.json").read_bytes())


def _status(env: dict, day: str = DAY0) -> dict[int, str]:
    return {e["slot"]: e["status"] for e in _ledger(env, day)["slots"]}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(env: dict, at: datetime) -> list[str]:
    env["clock"].now = at
    return close_days(env["cfg"], env["clock"])


def test_no_day_closes_before_its_end(env: dict) -> None:
    _fire(env, 0)
    assert _close(env, DAY1 - timedelta(minutes=6)) == []
    assert not (env["run"] / "ledger").exists()


def test_day_close_gives_every_slot_exactly_one_status_and_fills_missed(env: dict) -> None:
    _fire(env, 0)
    _fire(env, 3, offset=61)  # LATE
    _fire(env, 5)  # restart between slots: binding re-read, next slot admitted
    assert _close(env, DAY1 - timedelta(minutes=5)) == [DAY0]
    st = _status(env)
    assert list(st) == list(range(96))
    assert (st[0], st[3], st[5]) == ("FILE_COMPLETE", "LATE", "FILE_COMPLETE")
    assert {st[i] for i in (1, 2, 4, *range(6, 96))} == {"MISSED"}
    assert _state(env).final[1] == "MISSED"


def test_ledger_file_entries_name_the_file_and_its_sha(env: dict) -> None:
    _fire(env, 0)
    _close(env, DAY1)
    entry = _ledger(env)["slots"][0]
    path = env["run"] / "slots" / "slot_0000.jsonl.gz"
    assert entry == {
        "slot": 0,
        "scheduled_utc": SLOTS[0].isoformat(),
        "status": "FILE_COMPLETE",
        "file": "slots/slot_0000.jsonl.gz",
        "sha256": _sha(path),
    }
    missed = _ledger(env)["slots"][1]
    assert (missed["status"], missed["file"], missed["sha256"]) == ("MISSED", None, None)


def test_late_firing_after_close_cannot_change_a_missed_slot(env: dict) -> None:
    _fire(env, 0)
    _close(env, DAY1)
    before = (env["run"] / "ledger" / f"ledger_{DAY0}.json").read_bytes()
    _fire(env, 95, offset=600)
    assert _state(env).final[95] == "MISSED"
    assert (env["run"] / "ledger" / f"ledger_{DAY0}.json").read_bytes() == before


def test_after_an_abort_unrecorded_later_slots_are_after_abort_and_earlier_gaps_missed(
    env: dict,
) -> None:
    _fire(env, 0)
    env["t"].replies["time"] = Response(418, [], b"")
    _fire(env, 2)
    _close(env, DAY1)
    st = _status(env)
    assert (st[0], st[1], st[2]) == ("FILE_COMPLETE", "MISSED", "FILE_PARTIAL")
    assert {st[i] for i in range(3, 96)} == {"AFTER_ABORT"}


def test_a_crashed_slot_is_recovered_before_its_day_closes(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 0)
    _close(env, DAY1)
    assert _status(env)[0] == "FILE_PARTIAL"


def test_the_first_firing_of_a_new_day_closes_the_previous_day(env: dict) -> None:
    _fire(env, 0)
    _fire(env, 96)
    assert _status(env)[0] == "FILE_COMPLETE"
    assert _status(env)[95] == "MISSED"


def test_daily_manifest_lists_the_exact_inventory_and_dependencies(env: dict) -> None:
    _fire(env, 0)
    _fire(env, 1)
    _close(env, DAY1)
    m = _manifest(env)
    run = env["run"]
    expected = ["ledger/ledger_" + DAY0 + ".json", f"identity/identity_{DAY0}.jsonl.gz"]
    expected += [f"slots/slot_{i:04d}.jsonl.gz" for i in (0, 1)]
    expected += [
        f"{kind}/{i}/{n}.json"
        for i, names in (
            (0, ("exchangeInfo", "time", "depth_BTCUSD", "depth_ETHUSD")),
            (1, ("time", "depth_BTCUSD", "depth_ETHUSD")),
        )
        for kind in ("claims", "responses")
        for n in names
    ]
    assert m["day"] == DAY0
    assert sorted(m["files"]) == sorted(expected)
    assert all(m["files"][p] == _sha(run / p) for p in expected)
    assert m["dependencies"] == {
        f"slots/slot_{i:04d}.jsonl.gz": f"identity/identity_{DAY0}.jsonl.gz" for i in (0, 1)
    }


def test_closing_twice_changes_nothing(env: dict) -> None:
    _fire(env, 0)
    _close(env, DAY1)
    snap = {
        p: p.read_bytes()
        for p in env["run"].rglob("*")
        if p.is_file() and p.name != "run_log.jsonl"
    }
    assert _close(env, DAY1 + timedelta(minutes=1)) == []
    assert snap == {p: p.read_bytes() for p in snap}
    assert _state(env).abort is None


def test_a_crash_between_ledger_and_manifest_republishes_identically(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    real = runner.durable.publish_new
    calls = []

    def boom(path: Path, data: bytes) -> bool:
        calls.append(path)
        if path.name.startswith("MANIFEST_"):
            raise Crash()
        return real(path, data)

    monkeypatch.setattr(runner.durable, "publish_new", boom)
    with pytest.raises(Crash):
        _close(env, DAY1)
    monkeypatch.setattr(runner.durable, "publish_new", real)
    assert _close(env, DAY1) == [DAY0]
    assert _state(env).abort is None
    assert _manifest(env)["files"][f"ledger/ledger_{DAY0}.json"]


def test_nothing_closes_before_activation(env: dict) -> None:
    assert _close(env, END + timedelta(days=1)) == []
    assert not (env["run"] / "ledger").exists()


def test_seal_is_refused_before_the_end(env: dict) -> None:
    _fire(env, 0)
    env["clock"].now = END - timedelta(seconds=1)
    with pytest.raises(RunNotEnded):
        seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    assert not (env["run"] / "manifests" / "MANIFEST_RUN.json").exists()


def test_seal_closes_every_day_and_writes_the_run_manifest(env: dict) -> None:
    _fire(env, 0)
    env["clock"].now = END
    path = seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    m = json.loads(path.read_bytes())
    days = sorted({s.date().isoformat() for s in SLOTS})
    assert sorted(m["daily_manifests"]) == [f"manifests/MANIFEST_{d}.json" for d in days]
    assert m["start_record"] == {
        "name": env["cfg"].record_path.name,
        "sha256": _sha(env["cfg"].record_path),
    }
    assert (m["seal_sha256"], m["code_sha256"], m["config_sha256"]) == (
        env["cfg"].seal_sha,
        "c" * 64,
        "d" * 64,
    )
    assert m["terminal_status"] == "COMPLETE"
    assert set(m["run_files"]) == {"activation.json", "state.json", "run_log.jsonl"}
    assert all(m["run_files"][p] == _sha(env["run"] / p) for p in m["run_files"])
    assert m["voided_start_records"] == []


def test_aborted_run_manifest_names_the_abort(env: dict) -> None:
    env["t"].replies["time"] = Response(418, [], b"")
    _fire(env, 0)
    env["clock"].now = END
    path = seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    assert json.loads(path.read_bytes())["terminal_status"] == "ABORTED_BAN"


def test_after_the_seal_a_firing_writes_nothing(env: dict) -> None:
    _fire(env, 0)
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    snap = {p: p.read_bytes() for p in env["run"].rglob("*") if p.is_file()}
    out = run_firing(env["cfg"], SLOTS[5], env["t"], env["clock"])
    assert out.kind == "SEALED"
    assert close_days(env["cfg"], env["clock"]) == []
    assert {p: p.read_bytes() for p in env["run"].rglob("*") if p.is_file()} == snap


def _snapshot(env: dict) -> dict[Path, bytes]:
    return {
        p: p.read_bytes() for p in env["run"].rglob("*") if p.is_file() and p.name != "run.lock"
    }


def test_a_second_seal_returns_the_manifest_and_writes_nothing(env: dict) -> None:
    _fire(env, 0)
    env["clock"].now = END
    path = seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    snap = _snapshot(env)
    assert seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64) == path
    assert _snapshot(env) == snap


def test_a_firing_that_takes_the_lock_after_the_seal_writes_nothing(env: dict) -> None:
    _fire(env, 0)
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    snap = _snapshot(env)
    out = runner._locked_firing(env["cfg"], SLOTS[5], env["t"], env["clock"])
    assert out.kind == "SEALED"
    assert _snapshot(env) == snap


def test_lock_contention_never_touches_the_run_log(env: dict) -> None:
    _fire(env, 0)
    log = (env["run"] / "run_log.jsonl").read_bytes()
    with runner.run_lock(env["run"]) as held:
        assert held
        out = run_firing(env["cfg"], SLOTS[1], env["t"], env["clock"])
    assert out.kind == "LOCKED"
    assert (env["run"] / "run_log.jsonl").read_bytes() == log
    assert b"LOCKED" in (env["run"] / "lock_contention.jsonl").read_bytes()


def test_gap_after_an_abort_is_after_abort_even_before_a_late_slot(env: dict) -> None:
    _fire(env, 0)
    env["t"].replies["time"] = Response(418, [], b"")
    _fire(env, 1)
    _fire(env, 3, offset=61)  # LATE is decided before the abort (§3b)
    _close(env, DAY1)
    st = _status(env)
    assert (st[1], st[2], st[3], st[4]) == ("FILE_PARTIAL", "AFTER_ABORT", "LATE", "AFTER_ABORT")
    assert _state(env).abort_slot == 1
