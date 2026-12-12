"""§4 fail-closed evidence verification (PROTOCOL_DRAFT_v5). Synthetic runs only; no network."""

import gzip
import json
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pytest

from tests.test_book_sample_admission import AUTH, SEAL, _write_record
from tests.test_book_sample_identity import ALL_ZERO_OK
from tests.test_book_sample_runner import SLOTS, Clock, Transport, _fire
from tools.book_sample.admission import generate_slots, start_from_authorization
from tools.book_sample.runner import Response, RunConfig, seal
from tools.book_sample.verify import verify

END = SLOTS[0] - timedelta(minutes=5) + timedelta(days=14)


def _env(tmp_path: Path, rec: Path) -> dict:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    clock = Clock(SLOTS[0])
    cfg = RunConfig(run_dir=run, record_path=rec, seal_sha=SEAL, zero=ALL_ZERO_OK)
    return {"cfg": cfg, "run": run, "clock": clock, "t": Transport(clock, run)}


def _seal(env: dict) -> None:
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)


@pytest.fixture
def done(tmp_path: Path) -> dict:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    _fire(env, 1)
    _fire(env, 3, offset=61)
    _seal(env)
    return env


def _check(env: dict) -> list[str]:
    return verify(env["run"], env["cfg"].record_path)


def _has(problems: list[str], word: str) -> bool:
    return any(word in p for p in problems)


def test_a_clean_run_verifies(done: dict) -> None:
    assert _check(done) == []


def test_missing_run_manifest_fails(tmp_path: Path) -> None:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    assert _has(_check(env), "MANIFEST_RUN")


def test_unlisted_extra_file_fails(done: dict) -> None:
    (done["run"] / "slots" / "slot_0002.jsonl.gz").write_bytes(b"x")
    assert _has(_check(done), "unlisted")


def test_leftover_temp_file_fails(done: dict) -> None:
    (done["run"] / "state.json.tmp").write_bytes(b"{}")
    assert _has(_check(done), "unlisted")


def test_listed_but_absent_file_fails(done: dict) -> None:
    (done["run"] / "responses" / "1" / "time.json").unlink()
    assert _has(_check(done), "absent")


def test_hash_mismatch_fails(done: dict) -> None:
    (done["run"] / "claims" / "0" / "time.json").write_bytes(b"{}")
    assert _has(_check(done), "hash")


def test_undecodable_record_fails(done: dict) -> None:
    (done["run"] / "slots" / "slot_0001.jsonl.gz").write_bytes(gzip.compress(b"{not json\n"))
    assert _has(_check(done), "undecodable")


def test_edited_run_file_fails(done: dict) -> None:
    with open(done["run"] / "run_log.jsonl", "ab") as fh:
        fh.write(b'{"event": "late"}\n')
    assert _has(_check(done), "hash")


def test_edited_start_record_fails(done: dict) -> None:
    rec = done["cfg"].record_path
    rec.write_bytes(rec.read_bytes() + b" ")
    assert _has(_check(done), "start record")


def _rewrite_ledger(env: dict, fn: Callable[[dict], object]) -> None:
    """Edit the day-0 ledger and re-hash the chain, so only the semantic check can catch it."""
    import hashlib

    run = env["run"]
    day = SLOTS[0].date().isoformat()
    lp = run / "ledger" / f"ledger_{day}.json"
    doc = json.loads(lp.read_bytes())
    fn(doc)
    lp.write_bytes(json.dumps(doc, sort_keys=True).encode())
    mp = run / "manifests" / f"MANIFEST_{day}.json"
    m = json.loads(mp.read_bytes())
    m["files"][f"ledger/ledger_{day}.json"] = hashlib.sha256(lp.read_bytes()).hexdigest()
    mp.write_bytes(json.dumps(m, sort_keys=True).encode())
    rp = run / "manifests" / "MANIFEST_RUN.json"
    r = json.loads(rp.read_bytes())
    r["daily_manifests"][f"manifests/MANIFEST_{day}.json"] = hashlib.sha256(
        mp.read_bytes()
    ).hexdigest()
    rp.write_bytes(json.dumps(r, sort_keys=True).encode())


def test_rehashed_chain_still_verifies(done: dict) -> None:
    _rewrite_ledger(done, lambda d: None)
    assert _check(done) == []


def test_slot_with_a_file_and_a_non_file_status_fails(done: dict) -> None:
    def to_missed(doc: dict) -> None:
        doc["slots"][1]["status"] = "MISSED"

    _rewrite_ledger(done, to_missed)
    assert _has(_check(done), "file and a non-file status")


def test_slot_that_issued_requests_cannot_be_non_file(done: dict) -> None:
    def drop_file(doc: dict) -> None:
        doc["slots"][1].update(status="MISSED", file=None, sha256=None)

    _rewrite_ledger(done, drop_file)
    problems = _check(done)
    assert _has(problems, "issued")
    assert _has(problems, "file and a non-file status")  # slot_0001 is still on disk


def test_ledger_missing_a_planned_slot_fails(done: dict) -> None:
    _rewrite_ledger(done, lambda d: d["slots"].pop(50))
    assert _has(_check(done), "planned slot")


def test_file_status_must_match_the_slot_records(done: dict) -> None:
    _rewrite_ledger(done, lambda d: d["slots"][0].update(status="FILE_PARTIAL"))
    assert _has(_check(done), "FILE_PARTIAL")


def test_unknown_status_fails(done: dict) -> None:
    _rewrite_ledger(done, lambda d: d["slots"][2].update(status="FINE"))
    assert _has(_check(done), "status")


@pytest.fixture
def voided(tmp_path: Path) -> dict:
    """Start record A voided, then B activated under the same seal; not yet sealed."""
    rec_a, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec_a)
    env["clock"].now = SLOTS[0] + timedelta(seconds=61)
    from tools.book_sample.runner import run_firing

    assert run_firing(env["cfg"], SLOTS[0], env["t"], env["clock"]).kind == "VOID"
    auth_b = SLOTS[0] + timedelta(minutes=2)
    rec_b, _ = _write_record(tmp_path, "B", auth_b)
    slots_b = generate_slots(start_from_authorization(auth_b))
    env["cfg"] = RunConfig(run_dir=env["run"], record_path=rec_b, seal_sha=SEAL, zero=ALL_ZERO_OK)
    env["clock"].now = slots_b[0]
    env["t"].slot = 0
    assert run_firing(env["cfg"], slots_b[0], env["t"], env["clock"]).kind == "ADMIT_FIRST"
    env["end"] = slots_b[0] - timedelta(minutes=5) + timedelta(days=14)
    return env


def _seal_b(env: dict) -> None:
    env["clock"].now = env["end"]
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)


def test_voided_run_verifies_and_lists_the_void(voided: dict) -> None:
    _seal_b(voided)
    assert _check(voided) == []
    m = json.loads((voided["run"] / "manifests" / "MANIFEST_RUN.json").read_bytes())
    assert len(m["voided_start_records"]) == 1


@pytest.mark.parametrize("before_seal", [True, False])
def test_deleted_void_file_fails(voided: dict, before_seal: bool) -> None:
    if not before_seal:
        _seal_b(voided)
    next((voided["run"] / "void").glob("*.json")).unlink()
    if before_seal:
        _seal_b(voided)
    assert _has(_check(voided), "void")


@pytest.mark.parametrize("before_seal", [True, False])
def test_edited_void_file_fails(voided: dict, before_seal: bool) -> None:
    if not before_seal:
        _seal_b(voided)
    path = next((voided["run"] / "void").glob("*.json"))
    path.write_bytes(path.read_bytes() + b" ")
    if before_seal:
        _seal_b(voided)
    assert _has(_check(voided), "void")


def test_void_added_after_activation_fails(voided: dict) -> None:
    (voided["run"] / "void" / ("e" * 64 + ".json")).write_bytes(b"{}")
    _seal_b(voided)
    assert _has(_check(voided), "activation")


def test_aborted_run_with_after_abort_slots_verifies(tmp_path: Path) -> None:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    env["t"].replies["time"] = Response(418, [], b"")
    _fire(env, 0)
    _seal(env)
    assert _check(env) == []


def test_run_manifest_must_cover_every_planned_day(done: dict) -> None:
    run = done["run"]
    rp = run / "manifests" / "MANIFEST_RUN.json"
    r = json.loads(rp.read_bytes())
    last = sorted(r["daily_manifests"])[-1]
    del r["daily_manifests"][last]
    (run / last).unlink()
    day = last.split("_")[-1][:-5]
    (run / "ledger" / f"ledger_{day}.json").unlink()
    rp.write_bytes(json.dumps(r, sort_keys=True).encode())
    assert _has(_check(done), "planned day")


# --- claims, responses and slot records agree (pre-review T4) ------------------------------------


@pytest.fixture
def fired(tmp_path: Path) -> dict:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    _fire(env, 1)
    return env


@pytest.mark.parametrize(
    "rel",
    ["claims/1/depth_BTCUSD.json", "responses/1/time.json", "claims/0/exchangeInfo.json"],
)
def test_evidence_deleted_before_the_seal_is_detected(fired: dict, rel: str) -> None:
    (fired["run"] / rel).unlink()
    _seal(fired)
    assert _has(_check(fired), "do not match")


def test_response_edited_before_the_seal_is_detected(fired: dict) -> None:
    p = fired["run"] / "responses" / "1" / "depth_ETHUSD.json"
    doc = json.loads(p.read_bytes())
    doc["http_status"] = 500
    p.write_bytes(json.dumps(doc, sort_keys=True).encode())
    _seal(fired)
    assert _has(_check(fired), "do not match")


def test_identity_response_edited_before_the_seal_is_detected(fired: dict) -> None:
    p = fired["run"] / "responses" / "0" / "exchangeInfo.json"
    doc = json.loads(p.read_bytes())
    doc["body_b64"] = ""
    p.write_bytes(json.dumps(doc, sort_keys=True).encode())
    _seal(fired)
    assert _has(_check(fired), "do not match")


def test_untampered_fired_run_verifies(fired: dict) -> None:
    _seal(fired)
    assert _check(fired) == []


# --- start record and dependencies (pre-review T10) ----------------------------------------------


def test_removed_countersignature_fails(done: dict) -> None:
    done["cfg"].record_path.with_name("A.countersign.json").unlink()
    assert _has(_check(done), "start record")


def test_wrong_slot_dependency_fails(done: dict) -> None:
    import hashlib

    run = done["run"]
    day = SLOTS[0].date().isoformat()
    mp = run / "manifests" / f"MANIFEST_{day}.json"
    m = json.loads(mp.read_bytes())
    m["dependencies"]["slots/slot_0001.jsonl.gz"] = None
    mp.write_bytes(json.dumps(m, sort_keys=True).encode())
    rp = run / "manifests" / "MANIFEST_RUN.json"
    r = json.loads(rp.read_bytes())
    r["daily_manifests"][f"manifests/MANIFEST_{day}.json"] = hashlib.sha256(
        mp.read_bytes()
    ).hexdigest()
    rp.write_bytes(json.dumps(r, sort_keys=True).encode())
    assert _has(_check(done), "dependencies")


def _set_slots(value: object) -> Callable[[dict], None]:
    def edit(doc: dict) -> None:
        doc["slots"] = value

    return edit


def _set_entry(**fields: object) -> Callable[[dict], None]:
    def edit(doc: dict) -> None:
        doc["slots"][0].update(fields)

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        _set_slots([None]),
        _set_slots(None),
        _set_slots("x"),
        _set_slots([1, 2]),
        _set_entry(slot="0"),
        _set_entry(file=5),
        _set_entry(file=["slots/slot_0000.jsonl.gz"]),
        _set_entry(status=["COMPLETE"]),
    ],
    ids=[
        "null_entry",
        "null_slots",
        "str_slots",
        "int_entries",
        "str_slot",
        "int_file",
        "list_file",
        "list_status",
    ],
)
def test_wrong_shape_ledger_is_a_problem_not_a_crash(done: dict, edit: Callable) -> None:
    _rewrite_ledger(done, edit)
    assert _has(_check(done), "malformed ledger entries")


def test_wrong_shape_run_manifest_is_a_problem_not_a_crash(done: dict) -> None:
    rp = done["run"] / "manifests" / "MANIFEST_RUN.json"
    doc = json.loads(rp.read_bytes())
    doc["daily_manifests"] = list(doc["daily_manifests"])
    rp.write_bytes(json.dumps(doc).encode())
    assert _has(_check(done), "MANIFEST_RUN")


@pytest.mark.parametrize("head", [[], None, "x", 3])
def test_wrong_shape_slot_header_is_a_problem_not_a_crash(done: dict, head: object) -> None:
    path = done["run"] / "slots" / "slot_0000.jsonl.gz"
    lines = gzip.decompress(path.read_bytes()).splitlines()
    path.write_bytes(gzip.compress(b"\n".join([json.dumps(head).encode(), *lines[1:]])))
    assert _check(done) != []


def test_wrong_shape_slot_record_is_a_problem_not_a_crash(done: dict) -> None:
    path = done["run"] / "slots" / "slot_0000.jsonl.gz"
    lines = gzip.decompress(path.read_bytes()).splitlines()
    path.write_bytes(gzip.compress(b"\n".join([lines[0], b"null", *lines[2:]])))
    assert _has(_check(done), "malformed slot or identity records")


@pytest.fixture
def remnant(torn: dict) -> dict:
    """A sealed run whose slot-1 time response was torn before its link (Codex R5)."""
    _seal(torn)
    return torn


@pytest.fixture
def torn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """An unsealed run whose slot-1 time response was torn and then quarantined."""
    from tests.test_book_sample_runner import Crash
    from tools.book_sample import durable

    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    real = durable.os.link

    def die(src: str, dst: str) -> None:
        if "responses" in str(dst) and str(dst).endswith("time.json"):
            raise Crash()
        real(src, dst)

    monkeypatch.setattr(durable.os, "link", die)
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    _fire(env, 3)
    return env


def test_quarantined_remnant_is_sealed_evidence_and_verifies(remnant: dict) -> None:
    run = json.loads((remnant["run"] / "manifests" / "MANIFEST_RUN.json").read_bytes())
    assert [r for r in run["run_files"] if r.startswith("recovery/")]
    assert _check(remnant) == []


def test_edited_or_deleted_remnant_fails(remnant: dict) -> None:
    path = next((remnant["run"] / "recovery").iterdir())
    path.write_bytes(b"x")
    assert _has(_check(remnant), "hash mismatch")
    path.unlink()
    assert _has(_check(remnant), "absent")


def test_void_log_is_sealed_with_the_run(voided: dict) -> None:
    _seal_b(voided)
    m = json.loads((voided["run"] / "manifests" / "MANIFEST_RUN.json").read_bytes())
    assert "void_log.jsonl" in m["run_files"]


@pytest.mark.parametrize("tamper", ["delete", "edit"])
@pytest.mark.parametrize("before_seal", [True, False])
def test_void_log_lost_or_edited_after_activation_fails(
    voided: dict, tamper: str, before_seal: bool
) -> None:
    if not before_seal:
        _seal_b(voided)
    log = voided["run"] / "void_log.jsonl"
    if tamper == "delete":
        log.unlink()
    else:
        log.write_bytes(b'{"name": "x.json", "sha256": "0"}\n')
    if before_seal:
        _seal_b(voided)
    assert _has(_check(voided), "void")


def test_wrong_shape_run_manifest_entry_is_reported_by_the_guard(done: dict) -> None:
    rp = done["run"] / "manifests" / "MANIFEST_RUN.json"
    doc = json.loads(rp.read_bytes())
    doc["start_record"] = "x"
    rp.write_bytes(json.dumps(doc).encode())
    assert _has(_check(done), "start record: malformed evidence")


def test_a_partial_remnant_is_kept_raw_and_still_verifies(tmp_path: Path) -> None:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    (env["run"] / "responses" / "0" / "x.json.tmp").write_bytes(b'{"par')
    _fire(env, 1)
    _seal(env)
    kept = [p.read_bytes() for p in (env["run"] / "recovery").iterdir()]
    assert kept == [b'{"par']
    assert _check(env) == []


def _rehash(env: dict) -> None:
    """Re-hash ledger entries, daily manifests and the run manifest after an edit, so only a
    semantic check can catch it."""
    import hashlib

    run = env["run"]

    def sha(rel: str) -> str:
        return hashlib.sha256((run / rel).read_bytes()).hexdigest()

    rp = run / "manifests" / "MANIFEST_RUN.json"
    r = json.loads(rp.read_bytes())
    for mrel in r["daily_manifests"]:
        m = json.loads((run / mrel).read_bytes())
        lrel = f"ledger/ledger_{m['day']}.json"
        ledger = json.loads((run / lrel).read_bytes())
        for e in ledger["slots"]:
            if e.get("file"):
                e["sha256"] = sha(e["file"])
        (run / lrel).write_bytes(json.dumps(ledger, sort_keys=True).encode())
        m["files"] = {rel: sha(rel) for rel in m["files"]}
        (run / mrel).write_bytes(json.dumps(m, sort_keys=True).encode())
        r["daily_manifests"][mrel] = sha(mrel)
    r["run_files"] = {rel: sha(rel) for rel in r["run_files"]}
    rp.write_bytes(json.dumps(r, sort_keys=True).encode())


def _edit_slot_record(env: dict, slot: int, name: str, fn: Callable[[dict], object]) -> None:
    """Apply ``fn`` to one request record in the slot file and its response file alike."""
    path = env["run"] / "slots" / f"slot_{slot:04d}.jsonl.gz"
    docs = [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    for d in docs[1:]:
        if d["name"] == name:
            fn(d)
            (env["run"] / "responses" / str(slot) / f"{name}.json").write_bytes(
                json.dumps(d, sort_keys=True).encode()
            )
    lines = b"".join(json.dumps(d, sort_keys=True).encode() + b"\n" for d in docs)
    path.write_bytes(gzip.compress(lines, mtime=0))


def test_rehash_helper_keeps_a_clean_run_clean(done: dict) -> None:
    _edit_slot_record(done, 1, "time", lambda d: None)
    _rehash(done)
    assert _check(done) == []


@pytest.mark.parametrize(
    "fn",
    [
        lambda d: d.pop("mono_start_ns"),
        lambda d: d.update(mono_end_ns="5"),
        lambda d: d.update(wall_start_utc=5),
        lambda d: d.update(body_sha256="0" * 64),
        lambda d: d.update(headers=[["a"]]),
    ],
    ids=["no_mono_start", "str_mono_end", "int_wall_start", "bad_body_sha", "bad_header"],
)
def test_matching_malformed_record_and_response_fail_verification(
    done: dict, fn: Callable[[dict], object]
) -> None:
    _edit_slot_record(done, 1, "depth_BTCUSD", fn)
    _rehash(done)
    assert _has(_check(done), "malformed request record")


@pytest.mark.parametrize("tamper", ["delete", "edit"])
def test_remnant_lost_or_edited_before_the_seal_fails(torn: dict, tamper: str) -> None:
    path = next((torn["run"] / "recovery").iterdir())
    if tamper == "delete":
        path.unlink()
    else:
        path.write_bytes(b"x")
    _seal(torn)
    assert _has(_check(torn), "remnant")


def test_remnant_without_a_quarantine_event_fails(remnant: dict) -> None:
    extra = remnant["run"] / "recovery" / ("planted." + "0" * 64 + ".remnant")
    extra.write_bytes(b"x")
    _rehash_run_files(remnant)
    assert _has(_check(remnant), "remnant")


def _rehash_run_files(env: dict) -> None:
    """List every file under recovery/ in the run manifest with its current hash."""
    import hashlib

    rp = env["run"] / "manifests" / "MANIFEST_RUN.json"
    r = json.loads(rp.read_bytes())
    for p in (env["run"] / "recovery").iterdir():
        r["run_files"][f"recovery/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    rp.write_bytes(json.dumps(r, sort_keys=True).encode())


def _naive(text: str) -> str:
    from datetime import datetime

    return datetime.fromisoformat(text).replace(tzinfo=None).isoformat()


@pytest.mark.parametrize("name", ["time", "depth_BTCUSD"])
@pytest.mark.parametrize("field", ["wall_start_utc", "wall_end_utc", "scheduled_utc"])
def test_sealed_record_with_a_naive_time_fails_verification(
    done: dict, name: str, field: str
) -> None:
    _edit_slot_record(done, 1, name, lambda d: d.update({field: _naive(d[field])}))
    _rehash(done)
    assert _has(_check(done), "malformed request record")


def test_sealed_identity_record_with_a_naive_time_fails_verification(done: dict) -> None:
    run = done["run"]
    path = next((run / "identity").glob("*.jsonl.gz"))
    docs = [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    docs[1]["wall_start_utc"] = _naive(docs[1]["wall_start_utc"])
    slot = docs[0]["slot"]
    (run / "responses" / str(slot) / "exchangeInfo.json").write_bytes(
        json.dumps(docs[1], sort_keys=True).encode()
    )
    lines = b"".join(json.dumps(d, sort_keys=True).encode() + b"\n" for d in docs)
    path.write_bytes(gzip.compress(lines, mtime=0))
    _rehash(done)
    assert _has(_check(done), "malformed request record")


def test_state_temp_then_normal_firings_day_close_and_seal_verifies(tmp_path: Path) -> None:
    rec, _ = _write_record(tmp_path, "A", AUTH)
    env = _env(tmp_path, rec)
    _fire(env, 0)
    (env["run"] / "state.json.tmp").write_bytes((env["run"] / "state.json").read_bytes())
    _fire(env, 1)
    _fire(env, 3, offset=61)
    _seal(env)
    assert _check(env) == []
