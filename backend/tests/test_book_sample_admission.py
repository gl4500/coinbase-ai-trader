"""§3, §3a-§3c start rule, start record, first activation and per-slot admission (PROTOCOL_DRAFT_v5).

Synthetic clock and temp directories only; no network.
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import pytest

from tools.book_sample import admission as adm
from tools.book_sample.admission import (
    ABORTED_BINDING,
    ADMIT,
    ADMIT_FIRST,
    AFTER_ABORT,
    DUPLICATE,
    EARLY,
    ENDED,
    LATE,
    NOT_A_SLOT,
    REFUSED_STALE_AUTH,
    REFUSED_START_RECORD,
    REFUSED_VOID,
    REFUSED_VOID_HISTORY,
    SKIPPED_COOLDOWN,
    VOID,
    admit,
    generate_slots,
    start_from_authorization,
)
from tools.book_sample.state import State

SEAL = "a" * 64
UTC = timezone.utc
AUTH = datetime(2027, 1, 4, 13, 30, tzinfo=UTC)
S = timedelta(seconds=1)


def _write_record(
    tmp: Path,
    name: str,
    auth: datetime,
    seal: str = SEAL,
    slots: Optional[list[datetime]] = None,
    countersign: bool = True,
) -> tuple[Path, str]:
    start = start_from_authorization(auth)
    doc = {
        "seal_sha256": seal,
        "authorization_utc": auth.isoformat(),
        "start_utc": start.isoformat(),
        "end_utc": (start + timedelta(days=14)).isoformat(),
        "slots": [s.isoformat() for s in (slots if slots is not None else generate_slots(start))],
    }
    path = tmp / f"{name}.json"
    path.write_bytes(json.dumps(doc, indent=1).encode())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if countersign:
        (tmp / f"{name}.countersign.json").write_text(
            json.dumps({"start_record_sha256": sha, "countersigned_by": "operator"})
        )
    return path, sha


@pytest.fixture
def env(tmp_path: Path) -> dict:
    run = tmp_path / "run"
    run.mkdir()
    rec, sha = _write_record(tmp_path, "A", AUTH)
    slots = generate_slots(start_from_authorization(AUTH))
    return {"tmp": tmp_path, "run": run, "rec": rec, "sha": sha, "slots": slots}


def _admit(
    env: dict,
    scheduled: datetime,
    now: datetime,
    state: Optional[State] = None,
    rec: Optional[Path] = None,
) -> adm.Decision:
    return admit(env["run"], rec or env["rec"], SEAL, scheduled, now, state or State())


def test_start_rule_is_first_midnight_at_least_24h_after_authorization() -> None:
    assert start_from_authorization(AUTH) == datetime(2027, 1, 6, tzinfo=UTC)
    midnight = datetime(2027, 1, 4, tzinfo=UTC)
    assert start_from_authorization(midnight) == datetime(2027, 1, 5, tzinfo=UTC)


def test_slot_list_is_96_per_day_for_14_days_at_05_20_35_50() -> None:
    slots = generate_slots(datetime(2027, 1, 6, tzinfo=UTC))
    assert len(slots) == 1344
    assert slots[0] == datetime(2027, 1, 6, 0, 5, tzinfo=UTC)
    assert slots[1] - slots[0] == timedelta(minutes=15)
    assert {s.minute for s in slots} == {5, 20, 35, 50}
    assert slots[-1] == datetime(2027, 1, 19, 23, 50, tzinfo=UTC)


def test_timely_first_activation_then_timely_second_slot(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    d = _admit(env, s0, s0 + 30 * S)
    assert (d.kind, d.slot) == (ADMIT_FIRST, 0)
    act = json.loads((env["run"] / "activation.json").read_text())
    assert act["start_record_sha256"] == env["sha"]
    assert act["seal_sha256"] == SEAL
    assert _admit(env, s1, s1 + 60 * S).kind == ADMIT


def test_activation_is_fsynced_before_admission_returns(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = []
    real = adm.durable.os.fsync
    monkeypatch.setattr(adm.durable.os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    s0 = env["slots"][0]
    assert _admit(env, s0, s0).kind == ADMIT_FIRST
    assert synced


def test_early_firings_make_no_request_and_keep_the_slot(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    assert _admit(env, s0, s0 - S).kind == EARLY
    assert not (env["run"] / "activation.json").exists()
    assert _admit(env, s0, s0).kind == ADMIT_FIRST
    assert _admit(env, s1, s1 - S).kind == EARLY
    assert _admit(env, s1, s1 + S).kind == ADMIT


def test_missed_initial_activation_voids_the_record_and_refuses_later_firings(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    d = _admit(env, s0, s0 + 61 * S)
    assert d.kind == VOID
    void = env["run"] / "void" / f"{env['sha']}.json"
    assert json.loads(void.read_text())["start_record_sha256"] == env["sha"]
    assert not (env["run"] / "activation.json").exists()
    assert _admit(env, s1, s1).kind == REFUSED_VOID
    assert _admit(env, s0, s0).kind == REFUSED_VOID


def test_later_slot_lateness_is_late(env: dict) -> None:
    s0, s5 = env["slots"][0], env["slots"][5]
    _admit(env, s0, s0)
    assert _admit(env, s5, s5 + 61 * S).kind == LATE


def test_first_slot_deadline_is_not_applied_to_later_slots(env: dict) -> None:
    s0, s9 = env["slots"][0], env["slots"][9]
    _admit(env, s0, s0)
    assert _admit(env, s9, s9 + 59 * S).kind == ADMIT


def test_restart_reads_the_binding_from_disk(env: dict) -> None:
    s0, s7 = env["slots"][0], env["slots"][7]
    _admit(env, s0, s0)
    # A fresh process: nothing in memory, only the files.
    assert admit(env["run"], env["rec"], SEAL, s7, s7, State()).kind == ADMIT


def test_firing_at_or_after_end_makes_no_request(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0)
    end = start_from_authorization(AUTH) + timedelta(days=14)
    assert _admit(env, end, end).kind == ENDED
    assert _admit(env, env["slots"][-1], end).kind == ENDED


def test_off_list_times_and_slot_zero_after_activation_fetch_nothing(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0)
    odd = s0 + timedelta(minutes=7)
    assert _admit(env, odd, odd).kind == NOT_A_SLOT
    assert _admit(env, s0, s0 + S).kind == NOT_A_SLOT


def test_duplicate_firing_for_a_finalised_slot(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    _admit(env, s0, s0)
    state = State(final={1: "FILE_COMPLETE"})
    assert _admit(env, s1, s1, state).kind == DUPLICATE


def test_abort_and_cooldown(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    _admit(env, s0, s0)
    assert _admit(env, s1, s1, State(abort="ABORTED_RATE")).kind == AFTER_ABORT
    assert _admit(env, s1, s1, State(cooldown_until=s1 + 10 * S)).kind == SKIPPED_COOLDOWN
    assert _admit(env, s1, s1 + 10 * S, State(cooldown_until=s1 + 10 * S)).kind == ADMIT


def test_activation_bound_to_another_record_aborts(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0)
    rec_b, _ = _write_record(env["tmp"], "B", AUTH + timedelta(hours=1))
    s1 = env["slots"][1]
    assert _admit(env, s1, s1, rec=rec_b).kind == ABORTED_BINDING


def test_corrupt_activation_aborts(env: dict) -> None:
    s0, s1 = env["slots"][:2]
    _admit(env, s0, s0)
    (env["run"] / "activation.json").write_text("{")
    assert _admit(env, s1, s1).kind == ABORTED_BINDING


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.write_bytes(p.read_bytes() + b" "),  # bytes no longer match countersignature
        lambda p: p.with_name("A.countersign.json").unlink(),
    ],
)
def test_unverified_start_record_is_refused(env: dict, mutate: Callable[[Path], object]) -> None:
    mutate(env["rec"])
    s0 = env["slots"][0]
    assert _admit(env, s0, s0).kind == REFUSED_START_RECORD
    assert not (env["run"] / "activation.json").exists()


def test_start_record_for_another_seal_or_off_rule_slots_is_refused(env: dict) -> None:
    s0 = env["slots"][0]
    other, _ = _write_record(env["tmp"], "X", AUTH, seal="b" * 64)
    assert _admit(env, s0, s0, rec=other).kind == REFUSED_START_RECORD
    shifted = [s + timedelta(minutes=1) for s in env["slots"]]
    bad, _ = _write_record(env["tmp"], "Y", AUTH, slots=shifted)
    assert _admit(env, s0, s0, rec=bad).kind == REFUSED_START_RECORD


def test_void_then_fresh_record_same_seal_is_admitted_and_void_unchanged(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0 + 61 * S)
    void = env["run"] / "void" / f"{env['sha']}.json"
    before = void.read_bytes()
    auth_b = s0 + timedelta(minutes=2)
    rec_b, sha_b = _write_record(env["tmp"], "B", auth_b)
    b0 = generate_slots(start_from_authorization(auth_b))[0]
    d = _admit(env, b0, b0, rec=rec_b)
    assert d.kind == ADMIT_FIRST
    assert void.read_bytes() == before
    act = json.loads((env["run"] / "activation.json").read_text())
    assert act["start_record_sha256"] == sha_b


def test_replacement_needs_authorization_dated_after_the_void(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0 + 61 * S)
    rec_b, _ = _write_record(env["tmp"], "B", AUTH - timedelta(hours=30))
    b0 = generate_slots(start_from_authorization(AUTH - timedelta(hours=30)))[0]
    assert _admit(env, b0, b0, rec=rec_b).kind == REFUSED_STALE_AUTH


def test_replacement_refused_once_any_activation_exists_under_the_seal(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0 + 61 * S)
    (env["run"] / "activation.json").write_text(
        json.dumps({"start_record_sha256": "c" * 64, "seal_sha256": SEAL})
    )
    auth_b = s0 + timedelta(minutes=2)
    rec_b, _ = _write_record(env["tmp"], "B", auth_b)
    b0 = generate_slots(start_from_authorization(auth_b))[0]
    assert _admit(env, b0, b0, rec=rec_b).kind == ABORTED_BINDING


def test_void_file_is_never_overwritten(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0 + 61 * S)
    void = env["run"] / "void" / f"{env['sha']}.json"
    before = void.read_bytes()
    assert _admit(env, s0, s0 + 600 * S).kind == REFUSED_VOID
    assert void.read_bytes() == before


def test_state_round_trips_and_missing_is_fresh(tmp_path: Path) -> None:
    from tools.book_sample.state import load_state, save_state

    path = tmp_path / "state.json"
    assert load_state(path) == State()
    st = State(
        abort="ABORTED_RATE",
        cooldown_until=AUTH,
        daily_429={"2027-01-06": 2},
        last_update_id={"BTCUSD": 7},
        final={3: "LATE", 1: "FILE_COMPLETE"},
    )
    save_state(path, st)
    assert load_state(path) == st
    assert not path.with_name("state.json.tmp").exists()


@pytest.mark.parametrize("text", ["{", "[]", '{"abort": null}', ""])
def test_corrupt_state_raises_and_is_not_reinitialised(tmp_path: Path, text: str) -> None:
    from tools.book_sample.state import StateCorrupt, load_state

    path = tmp_path / "state.json"
    path.write_text(text)
    with pytest.raises(StateCorrupt):
        load_state(path)
    assert path.read_text() == text


def test_exclusive_write_never_replaces(tmp_path: Path) -> None:
    from tools.book_sample.durable import exclusive_write

    path = tmp_path / "a" / "x.json"
    exclusive_write(path, b"1")
    with pytest.raises(FileExistsError):
        exclusive_write(path, b"2")
    assert path.read_bytes() == b"1"


def test_activation_records_the_void_inventory(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0 + 61 * S)
    void = env["run"] / "void" / f"{env['sha']}.json"
    auth_b = s0 + timedelta(minutes=2)
    rec_b, _ = _write_record(env["tmp"], "B", auth_b)
    b0 = generate_slots(start_from_authorization(auth_b))[0]
    assert _admit(env, b0, b0, rec=rec_b).kind == ADMIT_FIRST
    act = json.loads((env["run"] / "activation.json").read_text())
    assert act["voids"] == {void.name: hashlib.sha256(void.read_bytes()).hexdigest()}


def test_activation_without_voids_records_an_empty_inventory(env: dict) -> None:
    s0 = env["slots"][0]
    _admit(env, s0, s0)
    assert json.loads((env["run"] / "activation.json").read_text())["voids"] == {}


def test_exclusive_write_is_complete_or_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.book_sample import durable

    path = tmp_path / "a" / "x.json"

    def boom(src: str, dst: str) -> None:
        raise OSError("killed")

    monkeypatch.setattr(durable.os, "link", boom)
    with pytest.raises(OSError):
        durable.exclusive_write(path, b"payload")
    assert not path.exists()


# --- void history kept independently of the void files (Codex R4) ------------------------------


def _void_a(env: dict) -> Path:
    s0 = env["slots"][0]
    assert _admit(env, s0, s0 + 61 * S).kind == VOID
    return env["run"] / "void" / f"{env['sha']}.json"


def _admit_b(env: dict) -> str:
    auth_b = env["slots"][0] + timedelta(minutes=2)
    rec_b, _ = _write_record(env["tmp"], "B", auth_b)
    b0 = generate_slots(start_from_authorization(auth_b))[0]
    return _admit(env, b0, b0, rec=rec_b).kind


def test_each_void_is_also_logged_with_its_hash(env: dict) -> None:
    void = _void_a(env)
    lines = (env["run"] / "void_log.jsonl").read_bytes().splitlines()
    assert [json.loads(x) for x in lines] == [
        {"name": void.name, "sha256": hashlib.sha256(void.read_bytes()).hexdigest()}
    ]


@pytest.mark.parametrize("tamper", ["delete", "edit"])
def test_void_lost_before_the_replacement_activates_is_refused(env: dict, tamper: str) -> None:
    void = _void_a(env)
    if tamper == "delete":
        void.unlink()
    else:
        void.write_bytes(void.read_bytes() + b" ")
    assert _admit_b(env) == REFUSED_VOID_HISTORY
    assert not (env["run"] / "activation.json").exists()


def test_void_whose_log_line_a_crash_lost_is_logged_before_activation(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Crash(BaseException):
        pass

    def die(run_dir: Path, name: str, sha: str) -> None:
        raise Crash()

    monkeypatch.setattr(adm, "_log_void", die)
    s0 = env["slots"][0]
    with pytest.raises(Crash):
        _admit(env, s0, s0 + 61 * S)
    monkeypatch.undo()
    void = env["run"] / "void" / f"{env['sha']}.json"
    assert void.exists() and not (env["run"] / "void_log.jsonl").exists()
    assert _admit_b(env) == ADMIT_FIRST
    logged = json.loads((env["run"] / "void_log.jsonl").read_bytes())
    assert logged == {"name": void.name, "sha256": hashlib.sha256(void.read_bytes()).hexdigest()}
