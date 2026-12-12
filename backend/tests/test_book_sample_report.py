"""§7 report, analysis pipeline and final manifest (PROTOCOL_DRAFT_v5). Synthetic runs; no network."""

import json
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Iterable

import pytest

from tests.test_book_sample_classify import NowTransport, _deep
from tests.test_book_sample_runner import SLOTS, _fire, _make_env, _ok
from tools.book_sample.classify import Observation
from tools.book_sample.cost import CostResult
from tools.book_sample.decide import decide
from tools.book_sample.ledger import EvidenceCollision
from tools.book_sample.report import NotSealed, build_report, run_analysis
from tools.book_sample.runner import seal
from tools.book_sample.verify import verify

END = SLOTS[0] - timedelta(minutes=5) + timedelta(days=14)
FEE = D("2")


@pytest.fixture
def env(tmp_path: Path) -> dict:
    e = _make_env(tmp_path)
    t = NowTransport(e["clock"], e["run"])
    t.replies.update(time="now", depth_BTCUSD=_ok(_deep()), depth_ETHUSD=_ok(_deep()))
    e["t"] = t
    return e


def _sealed(env: dict, slots: Iterable[int] = (0, 1)) -> None:
    for i in slots:
        _fire(env, i)
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)


def _analyse(env: dict, fee: object = FEE) -> Path:
    return run_analysis(env["run"], env["cfg"].record_path, env["cfg"].zero, fee)


def _report(env: dict) -> dict:
    return json.loads((env["run"] / "analysis" / "report.json").read_bytes())


def test_analysis_refuses_an_unsealed_run(env: dict) -> None:
    _fire(env, 0)
    with pytest.raises(NotSealed):
        _analyse(env)
    assert not (env["run"] / "analysis").exists()


def test_analysis_writes_report_and_final_manifest_and_still_verifies(env: dict) -> None:
    _sealed(env)
    final = json.loads(_analyse(env).read_bytes())
    assert set(final["analysis"]) == {"analysis/report.json", "analysis/report.md"}
    assert final["decision"] == _report(env)["decision"] == "INDETERMINATE"  # 2 of 1,344 slots
    assert verify(env["run"], env["cfg"].record_path) == []


def test_rerun_is_a_no_op(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    before = {p: p.read_bytes() for p in (env["run"] / "analysis").iterdir()}
    _analyse(env)
    assert before == {p: p.read_bytes() for p in (env["run"] / "analysis").iterdir()}


def test_a_different_fee_cannot_replace_the_report(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    with pytest.raises(EvidenceCollision):
        _analyse(env, fee=D("3"))


def test_report_holds_counts_coverage_and_distributions(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    btc = _report(env)["pairs"]["BTCUSD"]
    assert btc["counts"]["book_class"]["STRUCTURALLY_VALID"] == 2
    assert btc["counts"]["book_class"]["NO_RECORD"] == 1342
    assert btc["counts"]["slot_status"] == {"FILE_COMPLETE": 2, "MISSED": 1342}
    assert btc["coverage"]["overall"] == [2, 1344]
    assert btc["coverage"]["per_day"][SLOTS[0].date().isoformat()] == [2, 96]
    assert all(n == 192 for _, n in btc["coverage"]["per_weekday"].values())
    s = btc["sizes"]["500"]
    assert s["observed"]["n"] == 2
    assert s["sensitivity"]["n"] == 1344
    assert s["sensitivity"]["median"] == "Infinity"
    assert D(s["observed"]["median"]) == D(s["spread_bp"]["median"]) + D(s["impact_bp"]["median"])
    assert s["timing_qualified"]["n"] == 2 and s["paired"]["n"] == 2
    assert s["by_utc_hour"]["00"]["book_bp"]["n"] == 2
    assert len(s["worst"]) == 2
    assert btc["latency_seconds"]["n"] == 2


def test_analysis_without_the_fee_is_refused_and_writes_nothing(env: dict) -> None:
    _sealed(env)
    with pytest.raises(TypeError):
        _analyse(env, fee=None)
    assert not (env["run"] / "analysis").exists()


def test_failed_verification_gives_indeterminate_and_no_statistics(env: dict) -> None:
    _sealed(env)
    (env["run"] / "claims" / "0" / "time.json").write_bytes(b"{}")
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "evidence verification failed" in r["reasons"]
    assert any("hash mismatch" in p for p in r["verification_problems"])
    assert "pairs" not in r


def test_edited_analysis_output_fails_verification(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    md = env["run"] / "analysis" / "report.md"
    md.write_bytes(md.read_bytes() + b"x")
    assert any("hash mismatch" in p for p in verify(env["run"], env["cfg"].record_path))


def test_a_planted_report_before_the_final_manifest_is_a_collision(env: dict) -> None:
    _sealed(env)
    (env["run"] / "analysis").mkdir()
    (env["run"] / "analysis" / "report.json").write_bytes(b"{}")
    with pytest.raises(EvidenceCollision):
        _analyse(env)
    assert (env["run"] / "analysis" / "report.json").read_bytes() == b"{}"
    assert not (env["run"] / "manifests" / "MANIFEST_FINAL.json").exists()


def _obs(i: int, pair: str, bp: str, flags: Iterable[str] = ()) -> Observation:
    return Observation(
        i,
        pair,
        SLOTS[i].isoformat(),
        "FILE_COMPLETE",
        "STRUCTURALLY_VALID",
        flags=tuple(flags),
        costs={
            s: CostResult("COST", book_bp=D(bp), spread_bp=D(1), impact_bp=D(bp) - 1, residual=D(0))
            for s in (100, 500, 1500)
        },
    )


def test_worst_list_is_twenty_most_costly_with_infinity_first() -> None:
    obs = [_obs(i, p, str(i)) for i in range(30) for p in ("BTCUSD", "ETHUSD")]
    obs[0] = Observation(
        0,
        "BTCUSD",
        SLOTS[0].isoformat(),
        "FILE_COMPLETE",
        "STRUCTURALLY_VALID",
        costs={s: CostResult("DEPTH_EXHAUSTED") for s in (100, 500, 1500)},
    )
    r = build_report(obs, decide(obs, True, "COMPLETE"), [], "COMPLETE", FEE)
    worst = r["pairs"]["BTCUSD"]["sizes"]["500"]["worst"]
    assert len(worst) == 20
    assert (worst[0]["slot"], worst[0]["book_bp"], worst[0]["cost_status"]) == (
        0,
        "Infinity",
        "DEPTH_EXHAUSTED",
    )
    assert [w["slot"] for w in worst[1:4]] == [29, 28, 27]


def test_subsets_are_beside_not_instead_of_the_full_series() -> None:
    obs = [
        _obs(i, p, "5", flags=("SLOW",) if i % 2 else ())
        for i in range(10)
        for p in ("BTCUSD", "ETHUSD")
    ]
    obs += [_obs(10, "BTCUSD", "9", flags=("UNPAIRED",)), _obs(10, "ETHUSD", "9")]
    r = build_report(obs, decide(obs, True, "COMPLETE"), [], "COMPLETE", FEE)
    s = r["pairs"]["BTCUSD"]["sizes"]["500"]
    assert (s["observed"]["n"], s["timing_qualified"]["n"], s["paired"]["n"]) == (11, 5, 10)
    assert r["fee_line"]["round_trip_bp"] == "4"
    assert r["pairs"]["BTCUSD"]["counts"]["flags"]["SLOW"] == 5


def test_run_manifest_edited_after_the_final_manifest_fails(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    rm = env["run"] / "manifests" / "MANIFEST_RUN.json"
    rm.write_bytes(rm.read_bytes() + b" ")
    problems = verify(env["run"], env["cfg"].record_path)
    assert any("run manifest hash mismatch" in p for p in problems)


def test_malformed_final_manifest_fails(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    (env["run"] / "manifests" / "MANIFEST_FINAL.json").write_bytes(b"[]")
    assert any("MANIFEST_FINAL" in p for p in verify(env["run"], env["cfg"].record_path))


def test_failed_verification_stops_before_classification(env: dict) -> None:
    import gzip

    _sealed(env)
    (env["run"] / "slots" / "slot_0000.jsonl.gz").write_bytes(gzip.compress(b"{not json\n"))
    _analyse(env)
    assert _report(env)["decision"] == "INDETERMINATE"


def test_a_different_final_manifest_is_never_replaced(env: dict) -> None:
    _sealed(env)
    _analyse(env)
    fm = env["run"] / "manifests" / "MANIFEST_FINAL.json"
    fm.write_bytes(fm.read_bytes().replace(b"INDETERMINATE", b"PASS"))
    before = fm.read_bytes()
    with pytest.raises(EvidenceCollision):
        _analyse(env)
    assert fm.read_bytes() == before


def test_unmeasured_list_is_the_protocol_section_8_list() -> None:
    r = build_report([], decide([], False, "COMPLETE"), ["x"], "COMPLETE", FEE)
    assert len(r["cost_components"]["unmeasured"]) == 10
    assert r["cost_components"]["unmeasured"][-1] == "regimes outside these 14 days"


# --- crash during the analysis (pre-review T1) ---------------------------------------------------


def test_torn_report_temp_file_does_not_poison_the_retry(env: dict) -> None:
    _sealed(env)
    (env["run"] / "analysis").mkdir()
    (env["run"] / "analysis" / "report.json.tmp").write_bytes(b'{"decis')
    _analyse(env)
    assert _report(env)["verification_problems"] == []
    assert verify(env["run"], env["cfg"].record_path) == []


@pytest.mark.parametrize("dies_at", ["report.md", "MANIFEST_FINAL.json"])
def test_crash_between_analysis_publishes_then_retry_completes(
    env: dict, monkeypatch: pytest.MonkeyPatch, dies_at: str
) -> None:
    from tools.book_sample import durable

    _sealed(env)
    real = durable.publish_new

    def die(path: Path, data: bytes) -> bool:
        if path.name == dies_at:
            raise RuntimeError("killed")
        return real(path, data)

    monkeypatch.setattr(durable, "publish_new", die)
    with pytest.raises(RuntimeError):
        _analyse(env)
    monkeypatch.undo()
    _analyse(env)
    assert _report(env)["verification_problems"] == []
    assert verify(env["run"], env["cfg"].record_path) == []


def test_other_files_in_analysis_still_fail_before_the_final_manifest(env: dict) -> None:
    _sealed(env)
    (env["run"] / "analysis").mkdir()
    (env["run"] / "analysis" / "notes.txt").write_bytes(b"x")
    assert any("unlisted" in p for p in verify(env["run"], env["cfg"].record_path))


# --- terminal aborts still get a run manifest and a report (pre-review T6) ------------------------


def test_evidence_collision_run_is_sealed_and_reported_indeterminate(env: dict) -> None:
    _fire(env, 0)
    planted = env["run"] / "slots" / "slot_0001.jsonl.gz"
    planted.write_bytes(b"someone else's file")
    _fire(env, 1)
    env["clock"].now = END
    path = seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    m = json.loads(path.read_bytes())
    assert m["terminal_status"] == "ABORTED_EVIDENCE"
    assert SLOTS[0].date().isoformat() in m["unclosed_days"]
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "run aborted: ABORTED_EVIDENCE" in r["reasons"]
    assert planted.read_bytes() == b"someone else's file"


def test_corrupt_state_run_is_sealed_and_reported_indeterminate(env: dict) -> None:
    _fire(env, 0)
    (env["run"] / "state.json").write_text("{")
    env["clock"].now = END
    path = seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    m = json.loads(path.read_bytes())
    assert m["terminal_status"] == "ABORTED_STATE"
    assert len(m["unclosed_days"]) == 14
    _analyse(env)
    assert _report(env)["decision"] == "INDETERMINATE"
    assert (env["run"] / "state.json").read_text() == "{"


def test_a_complete_run_still_needs_every_day_closed(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.book_sample import ledger as ledger_mod
    from tools.book_sample.ledger import RunNotEnded

    _fire(env, 0)
    monkeypatch.setattr(
        ledger_mod, "close_ended_days", lambda run_dir, record, state, now: (state, [])
    )
    env["clock"].now = END
    with pytest.raises(RunNotEnded):
        seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)


def test_malformed_run_manifest_gives_an_indeterminate_report(env: dict) -> None:
    _sealed(env)
    (env["run"] / "manifests" / "MANIFEST_RUN.json").write_bytes(b"[]")
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert r["terminal_status"] == "UNKNOWN"


# --- report detail (pre-review T8, T9) -----------------------------------------------------------


def test_splits_carry_spread_and_impact_and_notional_counts() -> None:
    obs = [_obs(i, p, "5") for i in range(4) for p in ("BTCUSD", "ETHUSD")]
    r = build_report(obs, decide(obs, True, "COMPLETE"), [], "COMPLETE", FEE)
    s = r["pairs"]["BTCUSD"]["sizes"]["500"]
    for split in (s["by_utc_hour"]["00"], s["weekday"], s["weekend"]):
        assert set(split) >= {"book_bp", "spread_bp", "impact_bp"}
    assert s["by_utc_hour"]["00"]["spread_bp"]["median"] == "1"
    assert s["notional"] == {"None": 4}


def test_analysis_requires_the_fee() -> None:
    with pytest.raises(TypeError):
        build_report([], decide([], False, "COMPLETE"), ["x"], "COMPLETE", None)


def test_wrong_shape_ledger_gives_an_indeterminate_report(env: dict) -> None:
    _sealed(env)
    day = SLOTS[0].date().isoformat()
    (env["run"] / "ledger" / f"ledger_{day}.json").write_bytes(b'{"slots":[null]}')
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "pairs" not in r


def test_corrupt_pending_response_run_is_sealed_and_reported_indeterminate(env: dict) -> None:
    _fire(env, 0)
    env["t"].replies["depth_BTCUSD"] = "crash_after_send"
    with pytest.raises(BaseException):
        _fire(env, 1)
    (env["run"] / "responses" / "1" / "time.json").write_bytes(b"{")
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "run aborted: ABORTED_EVIDENCE" in r["reasons"]
    assert (env["run"] / "responses" / "1" / "time.json").read_bytes() == b"{"


def test_record_missing_timing_gives_an_indeterminate_report(env: dict) -> None:
    from tests.test_book_sample_verify import _edit_slot_record, _rehash

    _sealed(env)
    _edit_slot_record(env, 1, "depth_BTCUSD", lambda d: d.pop("mono_start_ns"))
    _rehash(env)
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "pairs" not in r


def test_record_with_a_naive_wall_time_gives_an_indeterminate_report(env: dict) -> None:
    from tests.test_book_sample_verify import _edit_slot_record, _naive, _rehash

    _sealed(env)
    _edit_slot_record(
        env, 1, "depth_BTCUSD", lambda d: d.update(wall_start_utc=_naive(d["wall_start_utc"]))
    )
    _rehash(env)
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "pairs" not in r


@pytest.mark.parametrize("where", ["classify_run", "_pair"])
def test_analysis_error_on_verified_evidence_gives_indeterminate_not_a_crash(
    env: dict, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    from tools.book_sample import report as report_mod

    _sealed(env)

    def broken(*a: object, **k: object) -> None:
        raise TypeError("can't subtract offset-naive and offset-aware datetimes")

    monkeypatch.setattr(report_mod, where, broken)
    _analyse(env)
    r = _report(env)
    assert r["decision"] == "INDETERMINATE"
    assert "pairs" not in r
    assert r["verification_problems"] == ["analysis failed on verified evidence: TypeError"]
