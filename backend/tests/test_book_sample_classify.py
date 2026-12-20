"""§5 book class and flags, and §6 costs, per (slot, pair) from sealed evidence (PROTOCOL_DRAFT_v5).

Runs built with the fake transport and clock of the runner tests; no network.
"""

import json
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from tests.test_book_sample_identity import _info, _symbol
from tests.test_book_sample_runner import SLOTS, Crash, Transport, _fire, _make_env, _ok
from tools.book_sample.classify import SIZES, Observation, classify_run
from tools.book_sample.runner import Response, seal

END = SLOTS[0] - timedelta(minutes=5) + timedelta(days=14)


def _deep(uid: int = 100, bid: str = "100.00", ask: str = "100.01") -> bytes:
    """A book with 20 levels a side, 10 units each: every size is affordable."""
    b, a = D(bid), D(ask)
    return json.dumps(
        {
            "lastUpdateId": uid,
            "bids": [[str(b - D("0.01") * i), "10"] for i in range(20)],
            "asks": [[str(a + D("0.01") * i), "10"] for i in range(20)],
        }
    ).encode()


class NowTransport(Transport):
    """`/time` answers with the fake wall clock; ``jump`` moves the wall clock, not the monotonic one."""

    jump = 0.0
    offset = 0.0

    def fetch(self, url: str, timeout: float) -> Response:
        if "/api/v3/time" in url and self.replies["time"] == "now":
            self.clock.now += timedelta(seconds=self.jump)
            ms = int((self.clock.now.timestamp() + self.offset) * 1000)
            self.replies["time"] = _ok(json.dumps({"serverTime": ms}).encode())
            try:
                return super().fetch(url, timeout)
            finally:
                self.replies["time"] = "now"
        return super().fetch(url, timeout)


@pytest.fixture
def env(tmp_path: Path) -> dict:
    e = _make_env(tmp_path)
    t = NowTransport(e["clock"], e["run"])
    t.replies.update(time="now", depth_BTCUSD=_ok(_deep()), depth_ETHUSD=_ok(_deep()))
    e["t"] = t
    return e


def _run(env: dict) -> dict[tuple[int, str], Observation]:
    env["clock"].now = END
    seal(env["cfg"], env["clock"], code_sha="c" * 64, config_sha="d" * 64)
    obs = classify_run(env["run"], env["cfg"].record_path, env["cfg"].zero)
    return {(o.slot, o.pair): o for o in obs}


def test_one_observation_per_planned_slot_and_pair(env: dict) -> None:
    _fire(env, 0)
    obs = _run(env)
    assert len(obs) == 2 * len(SLOTS)


def test_clean_slot_is_structurally_valid_with_costs_and_no_flags(env: dict) -> None:
    _fire(env, 0)
    o = _run(env)[(0, "BTCUSD")]
    assert (o.status, o.book_class, o.reason, o.flags) == (
        "FILE_COMPLETE",
        "STRUCTURALLY_VALID",
        None,
        (),
    )
    assert set(o.costs) == set(SIZES) == {100, 500, 1500}
    assert o.costs[500].status == "COST"
    assert o.costs[500].spread_bp == (D("0.01") / D("100.005")) * 10000
    assert o.scheduled_utc == SLOTS[0].isoformat()


def test_no_record_keeps_the_slot_status(env: dict) -> None:
    _fire(env, 0)
    _fire(env, 2, offset=61)
    obs = _run(env)
    assert (obs[(1, "BTCUSD")].book_class, obs[(1, "BTCUSD")].reason) == ("NO_RECORD", "MISSED")
    assert (obs[(2, "ETHUSD")].book_class, obs[(2, "ETHUSD")].reason) == ("NO_RECORD", "LATE")
    assert obs[(1, "BTCUSD")].costs == {}


def test_stop_before_the_depths_is_not_requested_with_its_reason(env: dict) -> None:
    env["t"].replies["time"] = Response(429, [("Retry-After", "60")], b"")
    _fire(env, 0)
    o = _run(env)[(0, "ETHUSD")]
    assert (o.book_class, o.reason) == ("NOT_REQUESTED", "STOPPED_AFTER_TIME_429")


def test_rate_limited_depth_and_the_pair_after_it(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = Response(429, [("Retry-After", "60")], b"")
    _fire(env, 0)
    obs = _run(env)
    assert obs[(0, "BTCUSD")].book_class == "RATE_LIMITED"
    assert obs[(0, "ETHUSD")].book_class == "NOT_REQUESTED"


def test_interrupted_depth_is_interrupted_and_never_a_book(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 0)
    obs = _run(env)
    assert obs[(0, "BTCUSD")].book_class == "INTERRUPTED"
    assert (obs[(0, "ETHUSD")].book_class, obs[(0, "ETHUSD")].reason) == (
        "NOT_REQUESTED",
        "INTERRUPTED",
    )


@pytest.mark.parametrize(
    "reply",
    [
        TimeoutError("timed out"),
        Response(302, [("Location", "https://example.com/")], b""),
        Response(500, [], b"{}"),
    ],
)
def test_http_errors(env: dict, reply: object) -> None:
    env["t"].replies["depth_ETHUSD"] = reply
    _fire(env, 0)
    assert _run(env)[(0, "ETHUSD")].book_class == "HTTP_ERROR"


def test_parse_error(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = _ok(b'{"lastUpdateId": true, "bids": [], "asks": []}')
    _fire(env, 0)
    assert _run(env)[(0, "BTCUSD")].book_class == "PARSE_ERROR"


def test_parse_error_is_checked_before_identity(env: dict) -> None:
    env["t"].replies["exchangeInfo"] = _ok(b"{}")
    env["t"].replies["depth_BTCUSD"] = _ok(b"[")
    _fire(env, 0)
    obs = _run(env)
    assert obs[(0, "BTCUSD")].book_class == "PARSE_ERROR"
    assert (obs[(0, "ETHUSD")].book_class, obs[(0, "ETHUSD")].reason) == (
        "IDENTITY_FAIL",
        "INVALID",
    )


def test_identity_failure_is_per_pair_and_per_day(env: dict) -> None:
    env["t"].replies["exchangeInfo"] = _ok(json.dumps(_info(_symbol("BTCUSD", "BTC"))).encode())
    _fire(env, 0)
    _fire(env, 1)
    env["t"].replies["exchangeInfo"] = _ok(json.dumps(_info()).encode())
    _fire(env, 96)
    obs = _run(env)
    assert obs[(0, "BTCUSD")].book_class == "STRUCTURALLY_VALID"
    assert [obs[(i, "ETHUSD")].book_class for i in (0, 1)] == ["IDENTITY_FAIL"] * 2
    assert obs[(96, "ETHUSD")].book_class == "STRUCTURALLY_VALID"


def test_interrupted_identity_fails_both_pairs_for_the_day(env: dict) -> None:
    env["t"].replies["exchangeInfo"] = "crash_after_send"
    with pytest.raises(Crash):
        _fire(env, 0)
    _fire(env, 1)
    obs = _run(env)
    for pair in ("BTCUSD", "ETHUSD"):
        assert (obs[(1, pair)].book_class, obs[(1, pair)].reason) == (
            "IDENTITY_FAIL",
            "INTERRUPTED",
        )


@pytest.mark.parametrize("code", [429, 500])
def test_identity_http_failure_fails_both_pairs(env: dict, code: int) -> None:
    env["t"].replies["exchangeInfo"] = Response(code, [("Retry-After", "1")], b"")
    _fire(env, 0)
    _fire(env, 1)
    o = _run(env)[(1, "BTCUSD")]
    assert o.book_class == "IDENTITY_FAIL"
    assert o.reason == ("RATE_LIMITED" if code == 429 else "HTTP_ERROR")


def test_crossed_book_is_invalid(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = _ok(_deep(bid="100.02", ask="100.01"))
    _fire(env, 0)
    assert _run(env)[(0, "BTCUSD")].book_class == "INVALID_BOOK"


def test_update_id_going_backwards_is_invalid(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = _ok(_deep(uid=200))
    _fire(env, 0)
    env["t"].replies["depth_BTCUSD"] = _ok(_deep(uid=199))
    _fire(env, 1)
    env["t"].replies["depth_BTCUSD"] = _ok(_deep(uid=200))
    _fire(env, 2)
    obs = _run(env)
    assert [obs[(i, "BTCUSD")].book_class for i in (0, 1, 2)] == [
        "STRUCTURALLY_VALID",
        "INVALID_BOOK",
        "STRUCTURALLY_VALID",
    ]


def test_slow_flag_above_two_seconds(env: dict) -> None:
    env["t"].step = 2.1
    _fire(env, 0)
    o = _run(env)[(0, "BTCUSD")]
    assert "SLOW" in o.flags
    assert o.depth_seconds == D("2.1")


@pytest.mark.parametrize("offset, flagged", [(2.5, True), (1.5, False), (-2.5, True)])
def test_clock_skew_threshold(env: dict, offset: float, flagged: bool) -> None:
    env["t"].offset = offset
    _fire(env, 0)
    assert ("CLOCK_SKEW" in _run(env)[(0, "BTCUSD")].flags) is flagged


def test_clock_skew_flag(env: dict) -> None:
    env["t"].replies["time"] = _ok(json.dumps({"serverTime": 1}).encode())
    _fire(env, 0)
    assert "CLOCK_SKEW" in _run(env)[(0, "BTCUSD")].flags


@pytest.mark.parametrize("reply", [Response(500, [], b""), "malformed"])
def test_time_unavailable_flag_keeps_the_book(env: dict, reply: object) -> None:
    env["t"].replies["time"] = _ok(b'{"serverTime": "x"}') if reply == "malformed" else reply
    _fire(env, 0)
    o = _run(env)[(0, "BTCUSD")]
    assert o.book_class == "STRUCTURALLY_VALID"
    assert "TIME_UNAVAILABLE" in o.flags
    assert "CLOCK_SKEW" not in o.flags


def test_clock_jump_flag(env: dict) -> None:
    env["t"].jump = 2.5
    _fire(env, 0)
    assert "CLOCK_JUMP" in _run(env)[(0, "BTCUSD")].flags


def test_unpaired_from_the_other_pairs_class(env: dict) -> None:
    env["t"].replies["depth_ETHUSD"] = Response(500, [], b"")
    _fire(env, 0)
    obs = _run(env)
    assert "UNPAIRED" in obs[(0, "BTCUSD")].flags
    assert obs[(0, "ETHUSD")].flags == ()


def test_unpaired_when_depth_starts_are_more_than_five_seconds_apart(env: dict) -> None:
    env["t"].step = 5.1
    _fire(env, 0)
    assert "UNPAIRED" in _run(env)[(0, "ETHUSD")].flags


def test_used_weight_and_skew_are_kept(env: dict) -> None:
    env["t"].replies["depth_BTCUSD"] = Response(200, [("x-mbx-used-weight-1m", "57")], _deep())
    _fire(env, 0)
    o = _run(env)[(0, "BTCUSD")]
    assert o.used_weight == 57
    assert abs(o.skew_seconds) < D("1")


def test_clock_jump_during_the_identity_request_counts(env: dict) -> None:
    class JumpOnIdentity(NowTransport):
        def fetch(self, url: str, timeout: float) -> Response:
            if "exchangeInfo" in url:
                self.clock.now += timedelta(seconds=2.5)
            return super().fetch(url, timeout)

    t = JumpOnIdentity(env["clock"], env["run"])
    t.replies.update(env["t"].replies)
    env["t"] = t
    _fire(env, 0)
    assert "CLOCK_JUMP" in _run(env)[(0, "BTCUSD")].flags


def test_exception_reason_is_the_exception_class(env: dict) -> None:
    env["t"].replies["depth_ETHUSD"] = TimeoutError("timed out")
    _fire(env, 0)
    assert _run(env)[(0, "ETHUSD")].reason == "TimeoutError"
