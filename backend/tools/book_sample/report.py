"""§7 report and the final manifest (PROTOCOL_DRAFT_v5).

``run_analysis`` verifies the sealed run, classifies it, decides, writes ``analysis/report.json`` and
``analysis/report.md`` and publishes ``manifests/MANIFEST_FINAL.json``. Every output is deterministic
(no timestamps) and published without replace, so a rerun on the same evidence is a no-op. When
verification fails the report records INDETERMINATE and the problems, and holds no statistics.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Callable, Optional, Sequence

from tools.book_sample import durable
from tools.book_sample.book import STRUCTURALLY_VALID
from tools.book_sample.classify import CLASSES, FLAGS, SIZES, UNPAIRED, Observation, classify_run
from tools.book_sample.cost import COST
from tools.book_sample.decide import (
    Decision,
    cost_or_inf,
    coverage,
    decide,
    nearest_rank,
    observed_series,
    sensitivity_series,
)
from tools.book_sample.identity import PAIRS, ZeroSemantics
from tools.book_sample.ledger import RUN_MANIFEST, EvidenceCollision, sha256_file
from tools.book_sample.verify import FINAL_MANIFEST, REPORT_JSON, REPORT_MD, verify

QUANTILES = {"median": Decimal("0.5"), "p90": Decimal("0.9"), "p99": Decimal("0.99")}
WORST_N = 20
UNMEASURED = (  # §8, verbatim list
    "account eligibility, KYC and the actual fee tier",
    "exchange order acceptance (the notional result is only a proxy)",
    "ACH/wire deposit, withdrawal and transfer costs and timing",
    "custody, counterparty and venue-failure risk",
    "the move between snapshot and order",
    "hidden or iceberg liquidity and queue position",
    "maker fills",
    "taxes",
    "costs of moving coins off the venue",
    "regimes outside these 14 days",
)
CLAIM_LIMIT = (
    "PASS means only that, under the stated fee scenario, the measured book cost over this 14-day "
    "pilot was within the inherited median threshold in both series. It does not establish that 4 bp "
    "is an adequate all-in cost, that the account is eligible or orders would be accepted, that fills "
    "would happen, any cost outside these 14 days, or any predictive edge. It approves no trade and no "
    "account action, and it is not a power calculation."
)


class NotSealed(Exception):
    """The run has no run manifest; it cannot be analysed."""


# A malformed but verified record raises one of these in classification or statistics.
_ANALYSIS_ERRORS = (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError)


def run_analysis(
    run_dir: Path, record_path: Path, zero: ZeroSemantics, taker_fee_bp: Decimal
) -> Path:
    """Verify, classify, decide, report, then publish the final manifest. Returns its path.

    ``taker_fee_bp`` is the re-captured published taker rate per side in bp. It is required: the
    outputs are permanent, and §7 requires the fee line. Raises TypeError without it, NotSealed
    without a run manifest, EvidenceCollision if an output differs.
    """
    _require_fee(taker_fee_bp)
    if not (run_dir / RUN_MANIFEST).exists():
        raise NotSealed(str(run_dir))
    problems = verify(run_dir, record_path)
    terminal = _terminal(run_dir / RUN_MANIFEST)
    report, decision = _analysis(run_dir, record_path, zero, problems, terminal, taker_fee_bp)
    _publish(run_dir, REPORT_JSON, _json(report))
    _publish(run_dir, REPORT_MD, render_markdown(report).encode())
    final = {
        "type": "final_manifest",
        "run_manifest": {RUN_MANIFEST: sha256_file(run_dir / RUN_MANIFEST)},
        "analysis": {rel: sha256_file(run_dir / rel) for rel in (REPORT_JSON, REPORT_MD)},
        "decision": decision.outcome,
    }
    _publish(run_dir, FINAL_MANIFEST, _json(final))
    return run_dir / FINAL_MANIFEST


def _analysis(
    run_dir: Path,
    record_path: Path,
    zero: ZeroSemantics,
    problems: list[str],
    terminal: str,
    taker_fee_bp: Decimal,
) -> tuple[dict, Decision]:
    """The report and decision. Classification runs only on verified evidence; if it, the decision
    or the statistics still fail on that evidence, the run is INDETERMINATE with no statistics."""
    if not problems:
        try:
            obs = classify_run(run_dir, record_path, zero)
            decision = decide(obs, verified=True, terminal_status=terminal)
            return build_report(obs, decision, [], terminal, taker_fee_bp), decision
        except _ANALYSIS_ERRORS as exc:
            problems = [f"analysis failed on verified evidence: {type(exc).__name__}"]
    decision = decide([], verified=False, terminal_status=terminal)
    return build_report([], decision, problems, terminal, taker_fee_bp), decision


def _terminal(path: Path) -> str:
    """The run manifest's terminal status, or UNKNOWN when it cannot be read (verification fails)."""
    try:
        status = json.loads(path.read_bytes())["terminal_status"]
    except (OSError, ValueError, KeyError, TypeError):
        return "UNKNOWN"
    return status if isinstance(status, str) else "UNKNOWN"


def build_report(
    obs: Sequence[Observation],
    decision: Decision,
    problems: Sequence[str],
    terminal_status: str,
    taker_fee_bp: Decimal,
) -> dict:
    """The §7 report as plain JSON-ready data. Statistics only when verification passed."""
    report = {
        "decision": decision.outcome,
        "reasons": list(decision.reasons),
        "medians_at_500": {f"{p} {k}": _num(m) for (p, k), m in decision.medians.items()},
        "terminal_status": terminal_status,
        "verification_problems": list(problems),
        "fee_line": _fee_line(_require_fee(taker_fee_bp)),
        "cost_components": {
            "fees": "the fee line above, never inside the book statistics",
            "book": "spread and impact from the returned order book",
            "unmeasured": list(UNMEASURED),
        },
        "claim_limit": CLAIM_LIMIT,
    }
    if problems:
        return report
    report["pairs"] = {p: _pair(obs, p) for p in PAIRS}
    return report


def _pair(obs: Sequence[Observation], pair: str) -> dict:
    mine = [o for o in obs if o.pair == pair]
    valid = [o for o in mine if o.book_class == STRUCTURALLY_VALID]
    (v, n), weekdays = coverage(obs, pair)
    by_day = Counter()
    planned_day = Counter()
    for o in mine:
        planned_day[o.scheduled_utc[:10]] += 1
        by_day[o.scheduled_utc[:10]] += o.book_class == STRUCTURALLY_VALID
    return {
        "counts": {
            "book_class": {c: sum(o.book_class == c for o in mine) for c in CLASSES},
            "slot_status": dict(sorted(Counter(o.status for o in mine).items())),
            "reason": dict(sorted(Counter(o.reason for o in mine if o.reason).items())),
            "flags": {f: sum(f in o.flags for o in valid) for f in FLAGS},
        },
        "coverage": {
            "overall": [v, n],
            "per_day": {d: [by_day[d], planned_day[d]] for d in sorted(planned_day)},
            "per_weekday": {d: list(x) for d, x in sorted(weekdays.items())},
        },
        "sizes": {str(s): _size(mine, valid, pair, s) for s in SIZES},
        "latency_seconds": _summary([o.depth_seconds for o in mine if o.depth_seconds is not None]),
        "skew_seconds": _summary([o.skew_seconds for o in valid if o.skew_seconds is not None]),
        "used_weight_1m": _summary(
            [Decimal(o.used_weight) for o in mine if o.used_weight is not None]
        ),
    }


def _size(mine: list[Observation], valid: list[Observation], pair: str, size: int) -> dict:
    computed = [o.costs[size] for o in valid if o.costs[size].status == COST]
    return {
        "cost_status": dict(sorted(Counter(o.costs[size].status for o in valid).items())),
        "observed": _dist(observed_series(mine, pair, size)),
        "sensitivity": _dist(sensitivity_series(mine, pair, size)),
        "spread_bp": _dist([c.spread_bp for c in computed]),
        "impact_bp": _dist([c.impact_bp for c in computed]),
        "timing_qualified": _dist(_series(valid, size, lambda o: not o.flags)),
        "paired": _dist(_series(valid, size, lambda o: UNPAIRED not in o.flags)),
        "notional": dict(sorted(Counter(str(c.notional) for c in computed).items())),
        "by_utc_hour": {
            f"{h:02d}": _split(valid, size, lambda o, h=h: _hour(o) == h) for h in range(24)
        },
        "weekday": _split(valid, size, lambda o: _weekday(o) < 5),
        "weekend": _split(valid, size, lambda o: _weekday(o) >= 5),
        "residual_cash_usd": _summary([c.residual for c in computed]),
        "worst": [
            {
                "slot": o.slot,
                "scheduled_utc": o.scheduled_utc,
                "class": o.book_class,
                "cost_status": o.costs[size].status,
                "book_bp": _num(cost_or_inf(o, size)),
                "flags": list(o.flags),
            }
            for o in sorted(valid, key=lambda o: (-cost_or_inf(o, size), o.slot))[:WORST_N]
        ],
    }


def _split(valid: list[Observation], size: int, keep: Callable[[Observation], bool]) -> dict:
    """The book cost and its spread/impact split for the books ``keep`` selects (§7)."""
    chosen = [o for o in valid if keep(o)]
    computed = [o.costs[size] for o in chosen if o.costs[size].status == COST]
    return {
        "book_bp": _dist([cost_or_inf(o, size) for o in chosen]),
        "spread_bp": _dist([c.spread_bp for c in computed]),
        "impact_bp": _dist([c.impact_bp for c in computed]),
    }


def _series(
    valid: list[Observation], size: int, keep: Callable[[Observation], bool]
) -> list[Decimal]:
    return [cost_or_inf(o, size) for o in valid if keep(o)]


def _dist(values: list[Decimal]) -> dict:
    """n, median, p90, p99 and max by nearest rank (+inf largest); None for an empty series."""
    out = {"n": len(values)}
    out.update({k: _num(nearest_rank(values, q)) for k, q in QUANTILES.items()})
    out["max"] = _num(max(values)) if values else None
    return out


def _summary(values: list[Decimal]) -> dict:
    out = _dist(values)
    out["min"] = _num(min(values)) if values else None
    return out


def _require_fee(taker_fee_bp: object) -> Decimal:
    """The taker rate as a finite Decimal >= 0. Raises TypeError otherwise."""
    if not isinstance(taker_fee_bp, Decimal) or not taker_fee_bp.is_finite() or taker_fee_bp < 0:
        raise TypeError(f"taker_fee_bp must be a finite Decimal >= 0, got {taker_fee_bp!r}")
    return taker_fee_bp


def _fee_line(taker_fee_bp: Decimal) -> dict:
    return {
        "round_trip_bp": _num(2 * taker_fee_bp),
        "note": "2 x the re-captured published taker rate; the account's actual tier is unverified",
    }


def render_markdown(report: dict) -> str:
    """A readable summary of ``report``; the JSON is the full record."""
    lines = [
        "# Binance.US book-cost sample: report",
        "",
        f"**Decision: {report['decision']}**",
        "",
        f"Terminal run status: {report['terminal_status']}",
        "",
    ]
    if report["reasons"]:
        lines += ["Reasons:", *[f"- {r}" for r in report["reasons"]], ""]
    if report["verification_problems"]:
        lines += [
            "Evidence verification failed; no statistics are reported:",
            *[f"- {p}" for p in report["verification_problems"]],
            "",
        ]
    lines += ["| Median at $500 | bp |", "|---|---|"]
    lines += [f"| {k} | {_show(v)} |" for k, v in report["medians_at_500"].items()]
    lines += [
        "",
        f"Fee line (separate): {_show(report['fee_line']['round_trip_bp'])} bp, "
        f"{report['fee_line']['note']}.",
        "",
    ]
    for pair, data in report.get("pairs", {}).items():
        v, n = data["coverage"]["overall"]
        lines += [f"## {pair}", "", f"Structurally valid coverage: {v}/{n}", ""]
        lines += [
            "| Size | Series | n | median | p90 | p99 | max |",
            "|---|---|---|---|---|---|---|",
        ]
        for size, s in data["sizes"].items():
            for kind in ("observed", "sensitivity", "timing_qualified", "paired"):
                d = s[kind]
                lines.append(
                    f"| ${size} | {kind} | {d['n']} | {_show(d['median'])} | {_show(d['p90'])} "
                    f"| {_show(d['p99'])} | {_show(d['max'])} |"
                )
        lines += [""]
    lines += ["## Not measured", "", *[f"- {u}" for u in UNMEASURED], ""]
    lines += ["## Claim limit", "", CLAIM_LIMIT, ""]
    return "\n".join(lines)


def _show(value: Optional[str]) -> str:
    """Display only: bp rounded to 2 places; the JSON keeps the unrounded values."""
    if value is None:
        return "n/a"
    d = Decimal(value)
    return "+inf" if d.is_infinite() else f"{d:.2f}"


def _hour(o: Observation) -> int:
    return datetime.fromisoformat(o.scheduled_utc).hour


def _weekday(o: Observation) -> int:
    return datetime.fromisoformat(o.scheduled_utc).weekday()


def _num(value: Optional[Decimal]) -> Optional[str]:
    """Decimals as exact strings ("Infinity" for +inf), so JSON keeps every digit."""
    return None if value is None else str(value)


def _publish(run_dir: Path, rel: str, data: bytes) -> None:
    if not durable.publish_new(run_dir / rel, data):
        raise EvidenceCollision(rel)


def _json(doc: dict) -> bytes:
    return json.dumps(doc, indent=1, sort_keys=True).encode()
