"""§3e claims and crash recovery, §4 slot/identity evidence, §5 stops for one firing (PROTOCOL_DRAFT_v5).

Fake transport and fake clock only; no network.
"""

import base64
import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.test_book_sample_admission import AUTH, SEAL, _write_record
from tests.test_book_sample_identity import ALL_ZERO_OK, _info
from tools.book_sample import runner
from tools.book_sample.admission import generate_slots, start_from_authorization
from tools.book_sample.runner import Response, RunConfig, run_firing
from tools.book_sample.state import State, load_state, save_state

UTC = timezone.utc
SLOTS = generate_slots(start_from_authorization(AUTH))
DAY0 = SLOTS[0].date().isoformat()
NAMES = ("exchangeInfo", "time", "depth_BTCUSD", "depth_ETHUSD")


class Crash(BaseException):
    """A simulated process death; never caught by the runner."""


class Clock:
    def __init__(self, wall: datetime) -> None:
        self.now, self.mono = wall, 10**12

    def wall(self) -> datetime:
        return self.now

    def mono_ns(self) -> int:
        return self.mono

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)
        self.mono += int(seconds * 1e9)


def _name(url: str) -> str:
    for n in ("exchangeInfo", "time"):
        if f"/api/v3/{n}" in url:
            return n
    return "depth_BTCUSD" if "symbol=BTCUSD" in url else "depth_ETHUSD"


def _depth(uid: int = 100) -> bytes:
    return json.dumps(
        {"lastUpdateId": uid, "bids": [["100.00", "1"]], "asks": [["100.01", "1"]]}
    ).encode()


def _ok(body: bytes) -> Response:
    return Response(200, [("Content-Type", "application/json")], body)


def _defaults() -> dict[str, object]:
    return {
        "exchangeInfo": _ok(json.dumps(_info()).encode()),
        "time": _ok(b'{"serverTime": 1800000000000}'),
        "depth_BTCUSD": _ok(_depth()),
        "depth_ETHUSD": _ok(_depth()),
    }


class Transport:
    """Records each send; checks the activation and the claim exist before it."""

    def __init__(self, clock: Clock, run_dir: Path, step: float = 0.2) -> None:
        self.clock, self.run_dir, self.step = clock, run_dir, step
        self.replies, self.sent, self.slot = _defaults(), [], None

    def fetch(self, url: str, timeout: float) -> Response:
        assert timeout == 10
        name = _name(url)
        assert (self.run_dir / "activation.json").exists()
        claim = self.run_dir / "claims" / str(self.slot) / f"{name}.json"
        assert json.loads(claim.read_bytes())["url"] == url
        reply = self.replies[name]
        if reply == "crash_before_send":
            raise Crash()
        self.sent.append((self.slot, name))
        self.clock.advance(self.step)
        if reply == "crash_after_send":
            raise Crash()
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def env(tmp_path: Path) -> dict:
    return _make_env(tmp_path)


def _make_env(tmp_path: Path) -> dict:
    """A fresh run directory, start record A, fake clock at slot 0 and fake transport."""
    rec, _ = _write_record(tmp_path, "A", AUTH)
    run = tmp_path / "run"
    run.mkdir()
    clock = Clock(SLOTS[0])
    cfg = RunConfig(run_dir=run, record_path=rec, seal_sha=SEAL, zero=ALL_ZERO_OK)
    return {"cfg": cfg, "run": run, "clock": clock, "t": Transport(clock, run)}


def _fire(env: dict, i: int, offset: float = 1.0) -> runner.Outcome:
    env["clock"].now = SLOTS[i] + timedelta(seconds=offset)
    env["t"].slot = i
    return run_firing(env["cfg"], SLOTS[i], env["t"], env["clock"])


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]


def _slot_file(env: dict, i: int) -> Path:
    return env["run"] / "slots" / f"slot_{i:04d}.jsonl.gz"


def _records(env: dict, i: int) -> dict[str, dict]:
    return {r["name"]: r for r in _lines(_slot_file(env, i))[1:]}


def _identity(env: dict, day: str = DAY0) -> list[dict]:
    return _lines(env["run"] / "identity" / f"identity_{day}.jsonl.gz")


def _state(env: dict) -> State:
    return load_state(env["run"] / "state.json")


# --- complete firings ---------------------------------------------------------------------------


def test_first_firing_sends_identity_then_slot_requests_in_order(env: dict) -> None:
    out = _fire(env, 0)
    assert (out.kind, out.slot, out.status) == ("ADMIT_FIRST", 0, "FILE_COMPLETE")
    assert [n for _, n in env["t"].sent] == list(NAMES)
    ident = _identity(env)
    assert ident[0]["type"] == "identity" and ident[0]["day"] == DAY0
    assert ident[1]["name"] == "exchangeInfo"
    assert "symbols=%5B%22BTCUSD%22%2C%22ETHUSD%22%5D" in ident[1]["url"]
    head = _lines(_slot_file(env, 0))[0]
    assert head == {
        "type": "slot",
        "slot": 0,
        "scheduled_utc": SLOTS[0].isoformat(),
        "identity_file": f"identity_{DAY0}.jsonl.gz",
    }
    recs = _records(env, 0)
    assert list(recs) == ["time", "depth_BTCUSD", "depth_ETHUSD"]
    assert recs["depth_BTCUSD"]["url"] == (
        "https://api.binance.us/api/v3/depth?symbol=BTCUSD&limit=500"
    )
    assert _state(env).final == {0: "FILE_COMPLETE"}


def test_request_record_keeps_raw_evidence(env: dict) -> None:
    _fire(env, 0)
    r = _records(env, 0)["depth_BTCUSD"]
    body = base64.b64decode(r["body_b64"])
    assert body == _depth()
    assert r["body_sha256"] == hashlib.sha256(body).hexdigest()
    assert r["request_status"] == "RESPONSE"
    assert r["http_status"] == 200
    assert r["headers"] == [["Content-Type", "application/json"]]
    assert r["scheduled_utc"] == SLOTS[0].isoformat()
    assert r["mono_end_ns"] - r["mono_start_ns"] == int(0.2e9)
    assert datetime.fromisoformat(r["wall_end_utc"]) > datetime.fromisoformat(r["wall_start_utc"])


def test_later_slot_same_day_reuses_the_day_identity(env: dict) -> None:
    _fire(env, 0)
    out = _fire(env, 1)
    assert (out.kind, out.status) == ("ADMIT", "FILE_COMPLETE")
    assert [n for s, n in env["t"].sent if s == 1] == ["time", "depth_BTCUSD", "depth_ETHUSD"]
    assert _lines(_slot_file(env, 1))[0]["identity_file"] == f"identity_{DAY0}.jsonl.gz"


def test_first_admitted_firing_of_a_new_day_runs_that_days_identity(env: dict) -> None:
    _fire(env, 0)
    out = _fire(env, 96)
    assert out.status == "FILE_COMPLETE"
    assert [n for s, n in env["t"].sent if s == 96][0] == "exchangeInfo"
    assert _identity(env, SLOTS[96].date().isoformat())[1]["name"] == "exchangeInfo"


def test_admitted_firing_that_runs_past_the_window_completes(env: dict) -> None:
    env["t"].step = 30.0
    _fire(env, 0)
    assert len(env["t"].sent) == 4
    assert _state(env).final[0] == "FILE_COMPLETE"


def test_transport_exception_is_recorded_in_full_and_the_slot_continues(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = TimeoutError("timed out after 10 s")
    _fire(env, 0)
    r = _records(env, 0)["depth_BTCUSD"]
    assert r["request_status"] == "EXCEPTION"
    assert r["exception"]["class"] == "TimeoutError"
    assert r["exception"]["message"] == "timed out after 10 s"
    assert "Traceback" in r["exception"]["traceback"]
    assert [n for _, n in env["t"].sent][-1] == "depth_ETHUSD"
    assert _state(env).final[0] == "FILE_COMPLETE"


def test_redirect_is_recorded_not_followed(env: dict) -> None:
    env["t"].replies["time"] = Response(302, [("Location", "https://elsewhere.example/")], b"")
    _fire(env, 0)
    r = _records(env, 0)["time"]
    assert r["http_status"] == 302
    assert ["Location", "https://elsewhere.example/"] in r["headers"]
    assert [n for _, n in env["t"].sent].count("time") == 1


def test_valid_book_updates_last_update_id(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = _ok(_depth(uid=555))
    _fire(env, 0)
    assert _state(env).last_update_id == {"BTCUSD": 555, "ETHUSD": 100}


def test_book_under_a_failed_identity_does_not_update_last_update_id(env: dict) -> None:
    env["t"].replies["exchangeInfo"] = _ok(b"{}")
    _fire(env, 0)
    assert _state(env).last_update_id == {}


# --- §5 stops -----------------------------------------------------------------------------------

STOP_REASON = {
    "exchangeInfo": "STOPPED_AFTER_IDENTITY",
    "time": "STOPPED_AFTER_TIME",
    "depth_BTCUSD": "STOPPED_AFTER_BTC_DEPTH",
    "depth_ETHUSD": "STOPPED_AFTER_ETH_DEPTH",
}


@pytest.mark.parametrize("code", [429, 418])
@pytest.mark.parametrize("at", NAMES)
def test_early_stop_at_every_position(env: dict, at: str, code: int) -> None:
    env["t"].replies[at] = Response(code, [("Retry-After", "30")], b"")
    out = _fire(env, 0)
    names = [n for _, n in env["t"].sent]
    assert names == list(NAMES[: NAMES.index(at) + 1])
    recs = {**{r["name"]: r for r in _identity(env)[1:]}, **_records(env, 0)}
    for later in NAMES[NAMES.index(at) + 1 :]:
        assert recs[later]["request_status"] == "NOT_REQUESTED"
        assert recs[later]["reason"] == f"{STOP_REASON[at]}_{code}"
    assert recs[at]["http_status"] == code
    st = _state(env)
    expect = "FILE_COMPLETE" if at == "depth_ETHUSD" else "FILE_PARTIAL"
    assert out.status == st.final[0] == expect
    if code == 418:
        assert st.abort == "ABORTED_BAN" and st.cooldown_until is None
    else:
        assert st.abort is None
        assert st.daily_429 == {DAY0: 1}
        wall_end = datetime.fromisoformat(recs[at]["wall_end_utc"])
        assert st.cooldown_until == wall_end + timedelta(seconds=30)


def test_429_with_http_date_retry_after(env: dict) -> None:
    until = SLOTS[0] + timedelta(minutes=20)
    stamp = until.strftime("%a, %d %b %Y %H:%M:%S GMT")
    env["t"].replies["time"] = Response(429, [("Retry-After", stamp)], b"")
    _fire(env, 0)
    assert _state(env).cooldown_until == until


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("Retry-After", "soon")],
        [("Retry-After", "-5")],
        [("Retry-After", "1.5")],
        [("Retry-After", "Mon, 04 Jan 2027 00:00:00 GMT")],
    ],
)
def test_unusable_retry_after_ends_the_run(env: dict, headers: list) -> None:
    env["t"].replies["time"] = Response(429, headers, b"")
    _fire(env, 0)
    assert _state(env).abort == "ABORTED_RATE_UNSPECIFIED"


def test_third_429_in_one_utc_day_aborts(env: dict) -> None:
    env["t"].replies["time"] = Response(429, [("Retry-After", "60")], b"")
    for i in range(3):
        _fire(env, i)
    st = _state(env)
    assert st.daily_429 == {DAY0: 3}
    assert st.abort == "ABORTED_RATE"


def test_slot_inside_cooldown_is_skipped_without_requests(env: dict) -> None:
    env["t"].replies["time"] = Response(429, [("Retry-After", "1800")], b"")
    _fire(env, 0)
    before = len(env["t"].sent)
    out = _fire(env, 1)
    assert out.kind == "SKIPPED_COOLDOWN"
    assert len(env["t"].sent) == before
    assert _state(env).final[1] == "SKIPPED_COOLDOWN"
    assert not _slot_file(env, 1).exists()


def test_after_abort_later_slots_make_no_request(env: dict) -> None:
    env["t"].replies["time"] = Response(418, [], b"")
    _fire(env, 0)
    out = _fire(env, 1)
    assert out.kind == "AFTER_ABORT"
    assert len(env["t"].sent) == 2
    assert _state(env).final[1] == "AFTER_ABORT"


def test_late_firing_is_final_and_never_overwrites(env: dict) -> None:
    _fire(env, 0)
    _fire(env, 1)
    assert _fire(env, 1, offset=120).kind == "LATE"
    assert _state(env).final[1] == "FILE_COMPLETE"
    assert _fire(env, 2, offset=61).kind == "LATE"
    assert _state(env).final[2] == "LATE"


# --- §3e crash recovery -------------------------------------------------------------------------


@pytest.mark.parametrize("crash", ["crash_after_send", "crash_before_send"])
def test_crash_mid_slot_is_finalised_partial_on_restart_without_refetch(
    env: dict, crash: str
) -> None:
    _fire(env, 0)
    env["t"].replies["depth_BTCUSD"] = crash
    with pytest.raises(Crash):
        _fire(env, 1)
    env["t"].replies["depth_BTCUSD"] = _ok(_depth())
    out = _fire(env, 2)
    assert out.status == "FILE_COMPLETE"
    sends = [n for s, n in env["t"].sent if s == 1]
    expected = ["time", "depth_BTCUSD"] if crash == "crash_after_send" else ["time"]
    assert sends == expected
    recs = _records(env, 1)
    assert recs["time"]["request_status"] == "RESPONSE"
    assert recs["depth_BTCUSD"]["request_status"] == "INTERRUPTED_UNKNOWN"
    assert recs["depth_BTCUSD"]["url"].endswith("symbol=BTCUSD&limit=500")
    assert recs["depth_ETHUSD"] == {
        "type": "request",
        "name": "depth_ETHUSD",
        "scheduled_utc": SLOTS[1].isoformat(),
        "request_status": "NOT_REQUESTED",
        "reason": "INTERRUPTED",
    }
    assert _state(env).final[1] == "FILE_PARTIAL"
    assert (env["run"] / "claims" / "1" / "depth_BTCUSD.json").exists()


def test_crash_between_two_requests_marks_the_unclaimed_rest_interrupted(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    real = runner._claim

    def claim(run_dir: Path, slot: int, name: str, *rest: object) -> dict:
        if slot == 1 and name == "depth_BTCUSD":
            raise Crash()
        return real(run_dir, slot, name, *rest)

    monkeypatch.setattr(runner, "_claim", claim)
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.setattr(runner, "_claim", real)
    _fire(env, 2)
    recs = _records(env, 1)
    assert recs["time"]["request_status"] == "RESPONSE"
    assert recs["depth_BTCUSD"]["reason"] == "INTERRUPTED"
    assert recs["depth_ETHUSD"]["reason"] == "INTERRUPTED"
    assert _state(env).final[1] == "FILE_PARTIAL"


def test_interrupted_daily_identity(env: dict) -> None:
    env["t"].replies["exchangeInfo"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 0)
    env["t"].replies["exchangeInfo"] = _ok(json.dumps(_info()).encode())
    _fire(env, 1)
    assert _identity(env)[1]["request_status"] == "INTERRUPTED_UNKNOWN"
    assert {r["reason"] for r in _records(env, 0).values()} == {"INTERRUPTED"}
    assert _state(env).final[0] == "FILE_PARTIAL"
    assert [n for _, n in env["t"].sent].count("exchangeInfo") == 1


def test_crash_before_publish_rebuilds_the_complete_slot(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    monkeypatch.setattr(runner.durable, "publish_new", lambda *a: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    _fire(env, 2)
    assert _state(env).final[1] == "FILE_COMPLETE"
    assert {r["request_status"] for r in _records(env, 1).values()} == {"RESPONSE"}
    assert [n for s, n in env["t"].sent if s == 1] == ["time", "depth_BTCUSD", "depth_ETHUSD"]


def test_crash_after_publish_before_state_save_accepts_the_identical_file(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    monkeypatch.setattr(runner, "save_state", lambda *a: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    out = _fire(env, 2)
    st = _state(env)
    assert st.abort is None
    assert st.final == {0: "FILE_COMPLETE", 1: "FILE_COMPLETE", 2: "FILE_COMPLETE"}
    assert out.status == "FILE_COMPLETE"


def test_crash_recovery_applies_a_persisted_429_once(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    env["t"].replies["time"] = Response(429, [("Retry-After", "1")], b"")
    monkeypatch.setattr(runner, "save_state", lambda *a: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    env["t"].replies["time"] = _ok(b'{"serverTime": 1}')
    _fire(env, 2)
    assert _state(env).daily_429 == {DAY0: 1}


# --- evidence and state integrity ---------------------------------------------------------------


def test_slot_file_collision_aborts_and_keeps_the_existing_file(env: dict) -> None:
    _fire(env, 0)
    path = _slot_file(env, 1)
    path.write_bytes(b"someone else's bytes")
    out = _fire(env, 1)
    assert out.status is None
    assert path.read_bytes() == b"someone else's bytes"
    assert _state(env).abort == "ABORTED_EVIDENCE"
    assert 1 not in _state(env).final
    log = (env["run"] / "run_log.jsonl").read_text().splitlines()
    assert any(json.loads(x)["event"] == "ABORTED_EVIDENCE" for x in log)


def test_corrupt_state_aborts_without_requests_or_rewrite(env: dict) -> None:
    _fire(env, 0)
    (env["run"] / "state.json").write_text("{")
    out = _fire(env, 1)
    assert out.kind == "ABORTED_STATE"
    assert len(env["t"].sent) == 4
    assert (env["run"] / "state.json").read_text() == "{"


def test_held_lock_refuses_the_firing(env: dict) -> None:
    with runner.run_lock(env["run"]) as held:
        assert held
        out = _fire(env, 0)
    assert out.kind == "LOCKED"
    assert env["t"].sent == []
    assert _fire(env, 0).kind == "ADMIT_FIRST"


def test_not_admitted_firings_make_no_request(env: dict) -> None:
    assert _fire(env, 0, offset=-5).kind == "EARLY"
    assert env["t"].sent == []
    assert not (env["run"] / "claims").exists()


def test_run_log_records_every_firing(env: dict) -> None:
    _fire(env, 0, offset=-5)
    _fire(env, 0)
    events = [json.loads(x) for x in (env["run"] / "run_log.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["EARLY", "ADMIT_FIRST"]
    assert events[1]["slot"] == 0 and events[1]["status"] == "FILE_COMPLETE"


def test_state_saved_by_runner_is_loadable(env: dict) -> None:
    _fire(env, 0)
    save_state(env["run"] / "state.json", _state(env))
    assert _state(env).final == {0: "FILE_COMPLETE"}


@pytest.mark.parametrize(
    "url", ["http://api.binance.us/api/v3/time", "https://api.binance.com/api/v3/time"]
)
def test_real_transport_refuses_other_hosts_before_connecting(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner.http.client, "HTTPSConnection", None)
    with pytest.raises(ValueError):
        runner.HttpTransport().fetch(url, 10)


def test_interrupted_last_request_still_makes_the_slot_partial(env: dict) -> None:
    _fire(env, 0)
    env["t"].replies["depth_ETHUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 1)
    env["t"].replies["depth_ETHUSD"] = _ok(_depth())
    _fire(env, 2)
    assert _records(env, 1)["depth_ETHUSD"]["request_status"] == "INTERRUPTED_UNKNOWN"
    assert _state(env).final[1] == "FILE_PARTIAL"


# --- torn writes (pre-review T5) -----------------------------------------------------------------


def test_empty_claim_directory_counts_as_never_claimed(env: dict) -> None:
    _fire(env, 0)
    (env["run"] / "claims" / "1").mkdir()
    out = _fire(env, 2)
    assert out.status == "FILE_COMPLETE"
    assert 1 not in _state(env).final


def test_crash_while_writing_a_claim_leaves_no_claim_and_the_temp_is_quarantined(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    real = runner.durable.os.link

    def die(src: str, dst: str) -> None:
        if "claims" in str(dst) and dst.endswith("depth_BTCUSD.json"):
            raise Crash()
        return real(src, dst)

    monkeypatch.setattr(runner.durable.os, "link", die)
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    torn = (env["run"] / "claims" / "1" / "depth_BTCUSD.json.tmp").read_bytes()
    _fire(env, 2)
    assert not list(env["run"].rglob("*.tmp"))
    recs = _records(env, 1)
    assert recs["depth_BTCUSD"]["request_status"] == "NOT_REQUESTED"
    assert [n for s, n in env["t"].sent if s == 1] == ["time"]
    moved = _quarantined(env)
    assert [e["path"] for e in moved] == ["claims/1/depth_BTCUSD.json.tmp"]
    assert moved[0]["sha256"] == hashlib.sha256(torn).hexdigest()
    assert (env["run"] / moved[0]["to"]).read_bytes() == torn


def test_crash_before_a_response_is_linked_is_interrupted(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    real = runner.durable.os.link

    def die(src: str, dst: str) -> None:
        if "responses" in str(dst) and dst.endswith("time.json"):
            raise Crash()
        return real(src, dst)

    monkeypatch.setattr(runner.durable.os, "link", die)
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    torn = (env["run"] / "responses" / "1" / "time.json.tmp").read_bytes()
    _fire(env, 2)
    assert _records(env, 1)["time"]["request_status"] == "INTERRUPTED_UNKNOWN"
    assert _state(env).final[1] == "FILE_PARTIAL"
    assert not list(env["run"].rglob("*.tmp"))
    assert [n for s, n in env["t"].sent if s == 1] == ["time"]
    moved = _quarantined(env)
    assert [e["path"] for e in moved] == ["responses/1/time.json.tmp"]
    remnant = env["run"] / moved[0]["to"]
    assert remnant.read_bytes() == torn
    assert json.loads(torn)["name"] == "time"  # the only copy of the raw response
    assert not (env["run"] / "responses" / "1" / "time.json").exists()


def _quarantined(env: dict) -> list[dict]:
    log = [json.loads(x) for x in (env["run"] / "run_log.jsonl").read_text().splitlines()]
    return [e for e in log if e["event"] == "TMP_QUARANTINED"]


def test_a_quarantined_remnant_is_never_replaced_by_a_later_one(env: dict) -> None:
    _fire(env, 0)
    (env["run"] / "state.json.tmp").write_bytes(b"first")
    _fire(env, 1)
    (env["run"] / "state.json.tmp").write_bytes(b"second")
    _fire(env, 2)
    kept = sorted(p.read_bytes() for p in (env["run"] / "recovery").iterdir())
    assert kept == [b"first", b"second"]


def test_a_temp_already_linked_with_identical_bytes_is_only_a_redundant_name(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fire(env, 0)
    real_unlink = runner.durable.Path.unlink

    def die(self: Path, *a: object, **k: object) -> None:
        if self.name == "time.json.tmp" and "responses" in self.parts:
            raise Crash()
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(runner.durable.Path, "unlink", die)
    with pytest.raises(Crash):
        _fire(env, 1)
    monkeypatch.undo()
    _fire(env, 2)
    assert _records(env, 1)["time"]["request_status"] == "RESPONSE"
    assert not (env["run"] / "recovery").exists()
    log = [json.loads(x) for x in (env["run"] / "run_log.jsonl").read_text().splitlines()]
    assert [e["path"] for e in log if e["event"] == "TMP_REDUNDANT"] == [
        "responses/1/time.json.tmp"
    ]


# --- corrupt pending evidence aborts the run without sends (Codex R2) --------------------------

# Raw bytes, or field overrides applied to the real record.
_CORRUPT: dict[str, object] = {
    "truncated": b"{",
    "null": b"null",
    "missing_keys": b'{"name": "time"}',
    "bad_headers": {"headers": "x"},
    "bad_header_pair": {"headers": [["Content-Type"]]},
    "bool_status": {"http_status": True},
    "wrong_slot": {"slot": 7},
    "wrong_name": {"name": "depth_BTCUSD"},
    "bool_mono": {"claimed_mono_ns": True},
    "no_mono_start": {"mono_start_ns": None},
    "str_mono_end": {"mono_end_ns": "5"},
    "int_wall_start": {"wall_start_utc": 5},
    "bad_body_sha": {"body_sha256": "0" * 64},
    "exception_on_response": {"exception": {"class": "X", "message": "", "traceback": ""}},
    "wrong_type": {"type": "slot"},
    "wrong_url": {"url": "https://api.binance.us/api/v3/depth"},
}
_DROP = {"no_mono_start"}  # these overrides delete the field instead of setting None
_RESPONSE_CASES = [
    "truncated",
    "null",
    "missing_keys",
    "bad_headers",
    "bad_header_pair",
    "bool_status",
    "no_mono_start",
    "str_mono_end",
    "int_wall_start",
    "bad_body_sha",
    "exception_on_response",
    "wrong_type",
    "wrong_url",
]
_CLAIM_CASES = ["truncated", "null", "missing_keys", "wrong_slot", "wrong_name", "bool_mono"]


def _crash_slot_1(env: dict) -> None:
    """Slot 0 completes; slot 1 dies after sending depth_BTCUSD (time has a response)."""
    _fire(env, 0)
    env["t"].replies["depth_BTCUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 1)
    env["t"].replies["depth_BTCUSD"] = _ok(_depth())


def _corrupt(env: dict, rel: str, kind: str) -> bytes:
    path = env["run"] / rel
    change = _CORRUPT[kind]
    if isinstance(change, dict):
        doc = json.loads(path.read_bytes())
        doc.update(change)
        if kind in _DROP:
            for key in change:
                del doc[key]
        data = json.dumps(doc).encode()
    else:
        assert isinstance(change, bytes)
        data = change
    path.write_bytes(data)
    return data


@pytest.mark.parametrize(
    "rel, kind",
    [("responses/1/time.json", k) for k in _RESPONSE_CASES]
    + [("claims/1/time.json", k) for k in _CLAIM_CASES],
)
def test_corrupt_pending_evidence_aborts_without_sends_and_keeps_its_bytes(
    env: dict, rel: str, kind: str
) -> None:
    _crash_slot_1(env)
    data = _corrupt(env, rel, kind)
    sent = len(env["t"].sent)
    _fire(env, 2)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"
    assert 1 not in _state(env).final
    assert (env["run"] / rel).read_bytes() == data
    log = [json.loads(x) for x in (env["run"] / "run_log.jsonl").read_bytes().splitlines()]
    assert any(e["event"] == "ABORTED_EVIDENCE" and e.get("path") == rel for e in log)


def test_corrupt_pending_evidence_at_the_fixed_end_still_seals(env: dict) -> None:
    _crash_slot_1(env)
    _corrupt(env, "responses/1/time.json", "truncated")
    env["clock"].now = SLOTS[0] - timedelta(minutes=5) + timedelta(days=14)
    path = runner.seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    m = json.loads(path.read_bytes())
    assert m["terminal_status"] == "ABORTED_EVIDENCE"
    assert DAY0 in m["unclosed_days"]
    assert len(env["t"].sent) == 6


def test_failed_persistence_of_the_evidence_abort_sends_nothing_and_retries(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _crash_slot_1(env)
    _corrupt(env, "responses/1/time.json", "truncated")
    sent = len(env["t"].sent)
    real = runner.save_state

    def failing(path: object, state: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(runner, "save_state", failing)
    with pytest.raises(OSError):
        _fire(env, 2)
    monkeypatch.setattr(runner, "save_state", real)
    _fire(env, 3)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"


def test_corrupt_identity_claim_found_while_collecting_aborts_without_sends(env: dict) -> None:
    _fire(env, 0)
    (env["run"] / "claims" / "0" / "exchangeInfo.json").write_bytes(b"{")
    sent = len(env["t"].sent)
    _fire(env, 1)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"


def test_codex_r7_depth_record_missing_timing_aborts_before_the_next_slot(env: dict) -> None:
    _fire(env, 0)
    env["t"].replies["depth_ETHUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 1)
    env["t"].replies["depth_ETHUSD"] = _ok(_depth())
    path = env["run"] / "responses" / "1" / "depth_BTCUSD.json"
    doc = json.loads(path.read_bytes())
    del doc["mono_start_ns"]
    path.write_bytes(json.dumps(doc).encode())
    sent = len(env["t"].sent)
    _fire(env, 2)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"


# --- the full request-record schema shared by recovery and the verifier (Codex R7) -------------


def _issued(env: dict) -> dict:
    _fire(env, 0)
    return _records(env, 0)["depth_BTCUSD"]


def _exception_record(env: dict) -> dict:
    env["t"].replies["time"] = OSError("reset")
    _fire(env, 0)
    return _records(env, 0)["time"]


_DEL = object()
_ISSUED_BREAKS = {
    "type": "slot",
    "name": "depth_XRPUSD",
    "scheduled_utc": "yesterday",
    "url": "https://api.binance.us/api/v3/time",
    "request_status": "DONE",
    "wall_start_utc": 5,
    "wall_end_utc": "later",
    "mono_start_ns": "1",
    "mono_end_ns": True,
    "http_status": "200",
    "headers": [["a", 1]],
    "body_b64": "!!",
    "body_sha256": "0" * 64,
    "exception": "boom",
    "extra": 1,
}


@pytest.mark.parametrize(
    "field", list(_ISSUED_BREAKS) + [f"-{k}" for k in _ISSUED_BREAKS if k != "extra"]
)
def test_schema_rejects_any_single_broken_field_of_an_issued_record(env: dict, field: str) -> None:
    r = _issued(env)
    assert runner.request_record_ok(r)
    if field.startswith("-"):
        del r[field[1:]]
    else:
        r[field] = _ISSUED_BREAKS[field]
    assert not runner.request_record_ok(r)


@pytest.mark.parametrize(
    "change",
    [
        {"http_status": 500},
        {"exception": None},
        {"exception": {"class": "X"}},
        {"exception": {"class": 1, "message": "", "traceback": ""}},
    ],
)
def test_schema_exception_record_needs_no_status_and_a_full_exception(
    env: dict, change: dict
) -> None:
    r = _exception_record(env)
    assert runner.request_record_ok(r)
    r.update(change)
    assert not runner.request_record_ok(r)


@pytest.mark.parametrize(
    "change",
    [{"claimed_wall_utc": 1}, {"claimed_mono_ns": "1"}, {"url": "x"}, {"extra": 1}],
)
def test_schema_interrupted_record(change: dict) -> None:
    r = {
        "type": "request",
        "name": "time",
        "scheduled_utc": SLOTS[0].isoformat(),
        "request_status": "INTERRUPTED_UNKNOWN",
        "url": runner.URLS["time"],
        "claimed_wall_utc": SLOTS[0].isoformat(),
        "claimed_mono_ns": 1,
    }
    assert runner.request_record_ok(r)
    r.update(change)
    assert not runner.request_record_ok(r)


@pytest.mark.parametrize("change", [{"reason": 1}, {"url": runner.URLS["time"]}])
def test_schema_not_requested_record(change: dict) -> None:
    r = {
        "type": "request",
        "name": "time",
        "scheduled_utc": SLOTS[0].isoformat(),
        "request_status": "NOT_REQUESTED",
        "reason": "INTERRUPTED",
    }
    assert runner.request_record_ok(r)
    r.update(change)
    assert not runner.request_record_ok(r)


def test_schema_rejects_a_non_record() -> None:
    assert not runner.request_record_ok(None)
    assert not runner.request_record_ok([])


# --- timestamps must carry a UTC offset (Codex R9) ---------------------------------------------


def _naive(text: str) -> str:
    """The same clock value with its UTC offset removed."""
    return datetime.fromisoformat(text).replace(tzinfo=None).isoformat()


@pytest.mark.parametrize("name", ["exchangeInfo", "time", "depth_BTCUSD"])
@pytest.mark.parametrize("field", ["wall_start_utc", "wall_end_utc", "scheduled_utc"])
@pytest.mark.parametrize("form", ["naive", "date_only", "offset"])
def test_pending_record_with_a_non_utc_time_aborts_without_sends(
    env: dict, name: str, field: str, form: str
) -> None:
    env["t"].replies["depth_ETHUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 0)
    env["t"].replies["depth_ETHUSD"] = _ok(_depth())
    path = env["run"] / "responses" / "0" / f"{name}.json"
    doc = json.loads(path.read_bytes())
    value = datetime.fromisoformat(doc[field])
    doc[field] = {
        "naive": _naive(doc[field]),
        "date_only": value.date().isoformat(),
        "offset": value.astimezone(timezone(timedelta(hours=5))).isoformat(),
    }[form]
    path.write_bytes(json.dumps(doc).encode())
    sent = len(env["t"].sent)
    _fire(env, 1)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"


@pytest.mark.parametrize("field", ["scheduled_utc", "claimed_wall_utc"])
def test_pending_claim_with_a_naive_time_aborts_without_sends(env: dict, field: str) -> None:
    _crash_slot_1(env)
    path = env["run"] / "claims" / "1" / "depth_BTCUSD.json"
    doc = json.loads(path.read_bytes())
    doc[field] = _naive(doc[field])
    path.write_bytes(json.dumps(doc).encode())
    sent = len(env["t"].sent)
    _fire(env, 2)
    assert len(env["t"].sent) == sent
    assert _state(env).abort == "ABORTED_EVIDENCE"


# --- a temp copy of the mutable state file is never a redundant name (Codex R10) ---------------


def test_state_temp_identical_to_state_is_quarantined_not_redundant(env: dict) -> None:
    _fire(env, 0)
    state = env["run"] / "state.json"
    (env["run"] / "state.json.tmp").write_bytes(state.read_bytes())
    _fire(env, 1)
    log = [json.loads(x) for x in (env["run"] / "run_log.jsonl").read_text().splitlines()]
    assert not [e for e in log if e["event"] == "TMP_REDUNDANT"]
    assert [e["path"] for e in _quarantined(env)] == ["state.json.tmp"]
