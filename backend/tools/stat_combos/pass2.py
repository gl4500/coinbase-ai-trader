"""Family-M second pass on a net outcome derived from gross ``pnl`` (amendment A1 rev 2).

Plan: docs/superpowers/plans/2026-12-20-stat-combination-family-m-pass2.md (approved at 99fab5a).
Order: run dir outside the repo -> copy and verify pass 1's snapshot -> history and macro -> Q1
metadata -> pass-1 identity checks -> fallback exclusion -> features -> N_M -> design digest ->
manifest -> MANIFEST_WRITTEN -> Q2G outcomes -> family-M scoring -> outputs -> DONE.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from tools.stat_combos.clock import T_END
from tools.stat_combos.conditions import enumerate_rules, trial_count
from tools.stat_combos.family_m import M_K, M_MAX_SIZE, encode_features, m_folds, score_family_m
from tools.stat_combos.panel import macro_condition_bins
from tools.stat_combos.run import _load_grids, _log, _rule_scores, _run_dir, _vol_bins, _write_json
from tools.stat_combos.scoring import hurdle, propose
from tools.stat_combos.snapshot import (
    M_START,
    FallbackSplit,
    Metadata,
    Outcomes,
    SnapshotError,
    copy_verified_snapshot,
    is_within,
    load_gross_outcomes,
    load_metadata,
    pass2_query_digests,
    split_fallback,
)
from tools.stat_combos.stats_macro import macro_statistics

PLAN = "docs/superpowers/plans/2026-12-20-stat-combination-family-m-pass2.md"
PASS1_TYPE = "stat_combos_manifest"
COST_PER_SIDE = 0.006
SENSITIVITY_COSTS = (0.009, 0.004, 0.002)
LIMITS = (
    "The labelling cost, 0.6 % per side, is a hypothetical scenario chosen by the operator, not the"
    " account's actual fee.",
    "pnl is the paper book's gross result at last-trade fills; the derived net ignores slippage and"
    " spread, so it overstates what live fills would earn.",
    "Fallback-entry rows are excluded, so the cohort is not pass 1's; row-level feature identity"
    " with pass 1 is not provable (pass 1 recorded no feature digest).",
    "Family M measures selection among trades the system already took, not a treatment effect.",
)


@dataclass(frozen=True)
class Pass2Config:
    pass1_dir: Path
    history_dir: Path
    macro_path: Path
    out_root: Path
    code_commit: str


def execute_family_m_pass2(cfg: Pass2Config) -> Path:
    """Run the single family-M second pass and return its run directory.

    Raises SnapshotError, before any outcome is read, for an unsafe output root (inside the
    repository, or equal to or inside the pass 1 archive, checked before anything is written) or any
    failed identity check against pass 1.
    """
    p1 = read_pass1_manifest(cfg.pass1_dir)
    if is_within(Path(cfg.out_root), Path(cfg.pass1_dir)):
        raise SnapshotError(f"output root at or inside the pass 1 archive: {cfg.out_root}")
    run_dir = _run_dir(cfg.out_root)
    log = run_dir / "run_log.jsonl"
    copy = copy_verified_snapshot(cfg.pass1_dir, run_dir, p1["snapshot"]["file_sha256"])
    history = _load_grids(cfg.history_dir)
    macro_bytes = Path(cfg.macro_path).read_bytes()
    macro_digest = hashlib.sha256(macro_bytes).hexdigest()
    macro_bins = macro_condition_bins(macro_statistics(pd.read_parquet(io.BytesIO(macro_bytes))))
    meta = load_metadata(copy, M_START, T_END.to_pydatetime())
    check_pass1_identity(meta, p1)
    split = split_fallback(copy, meta)
    check_split(meta, split)
    feats, dims, codes = encode_features(
        split.cohort, _vol_bins(history.grids, split.cohort), macro_bins
    )
    n_m = trial_count(dims, M_MAX_SIZE, (0,))
    edges = pd.date_range(M_START, T_END.to_pydatetime(), periods=M_K + 1)
    digest = design_digest(split.cohort, feats, edges, dims, codes, n_m)
    manifest = {
        "type": "stat_combos_family_m_pass2",
        "plan": PLAN,
        "code_commit": cfg.code_commit,
        "pass1": {
            "run_id": Path(cfg.pass1_dir).name,
            "snapshot_sha256": p1["snapshot"]["file_sha256"],
            "q1_digest": p1["snapshot"]["q1_digest"],
            "eligible": p1["snapshot"]["eligible"],
            "family_m": p1["family_m"],
            "inputs": p1["inputs"],
        },
        "inputs": {**history.digests, str(cfg.macro_path): macro_digest},
        "rejected_histories": history.rejected,
        "queries": pass2_query_digests(),
        "fallback_excluded": len(split.fallback_ids),
        "fallback_partial_diagnostic": split.partial,
        "cohort_rows": len(split.cohort),
        "family_m": {
            "dims": dims,
            "codes": codes,
            "n": n_m,
            "hurdle": hurdle(n_m),
            "k": M_K,
            "max_size": M_MAX_SIZE,
        },
        "design_digest": digest,
        "cost_per_side": COST_PER_SIDE,
        "sensitivity_costs": list(SENSITIVITY_COSTS),
        "limits": list(LIMITS),
    }
    _write_json(run_dir / "manifest.json", manifest)
    _log(log, "MANIFEST_WRITTEN", n_m=n_m, fallback_excluded=len(split.fallback_ids))
    ids = split.cohort["id"].tolist()
    outs = {c: load_gross_outcomes(copy, ids, c) for c in (COST_PER_SIDE, *SENSITIVITY_COSTS)}
    primary = outs[COST_PER_SIDE]
    _log(log, "OUTCOMES_LOADED", rows=len(primary.frame), exclusions=primary.exclusions)
    trials = score_with_sensitivities(split.cohort, feats, dims, edges, n_m, outs)
    _log(log, "M_SCORED", trials=len(trials))
    _finish(run_dir, trials, n_m, primary, split)
    _log(log, "DONE")
    return run_dir


def read_pass1_manifest(pass1_dir: Path) -> dict:
    """Pass 1's manifest; raises SnapshotError unless it is a pass-1 search manifest."""
    path = Path(pass1_dir) / "manifest.json"
    try:
        man = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SnapshotError(f"cannot read pass 1 manifest {path}: {exc}") from exc
    if man.get("type") != PASS1_TYPE:
        raise SnapshotError(f"not a pass 1 manifest: type={man.get('type')!r}")
    return man


def check_pass1_identity(meta: Metadata, p1: Mapping) -> None:
    """Q1 over the copy must reproduce pass 1's digest, eligible count and exclusions."""
    snap = p1["snapshot"]
    if meta.digest != snap["q1_digest"]:
        raise SnapshotError("Q1 digest differs from pass 1's")
    if len(meta.cohort) != snap["eligible"]:
        raise SnapshotError(f"eligible rows {len(meta.cohort)} != pass 1's {snap['eligible']}")
    if meta.exclusions != snap["exclusions"]:
        raise SnapshotError(
            f"eligibility exclusions differ: {meta.exclusions} vs {snap['exclusions']}"
        )


def check_split(meta: Metadata, split: FallbackSplit) -> None:
    """The pass-2 cohort is pass 1's eligible set minus exactly the fallback rows."""
    kept, dropped, base = set(split.cohort["id"]), set(split.fallback_ids), set(meta.cohort["id"])
    if kept & dropped or kept | dropped != base:
        raise SnapshotError("pass-2 cohort is not pass 1's eligible set minus the fallback rows")


def design_digest(
    cohort: pd.DataFrame,
    feats: pd.DataFrame,
    edges: pd.DatetimeIndex,
    dims: Mapping[str, int],
    codes: Mapping[str, Sequence[str]],
    n_m: int,
) -> str:
    """SHA-256 over (id, fold, every feature code) per row in id order, plus dims, codes and N_M."""
    folds = m_folds(cohort["opened_at"], edges)
    names = list(dims)
    order = np.argsort(cohort["id"].to_numpy(), kind="stable")
    rows = [
        [int(cohort["id"].iloc[i]), int(folds[i]), *[int(feats[d].iloc[i]) for d in names]]
        for i in order
    ]
    doc = {
        "rows": rows,
        "dims": dict(dims),
        "codes": {k: list(v) for k, v in codes.items()},
        "n": int(n_m),
    }
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def score_with_sensitivities(
    cohort: pd.DataFrame,
    feats: pd.DataFrame,
    dims: Mapping[str, int],
    edges: pd.DatetimeIndex,
    n_m: int,
    outs: Mapping[float, Outcomes],
) -> pd.DataFrame:
    """Family-M trials labelled at COST_PER_SIDE; m at each sensitivity cost, recomputed per trade."""
    rules = enumerate_rules(dims, M_MAX_SIZE)

    def ret(o: Outcomes) -> np.ndarray:
        return cohort[["id"]].merge(o.frame, on="id", how="left")["ret"].to_numpy(dtype=float)

    trials = pd.DataFrame(
        score_family_m(feats, cohort["opened_at"], ret(outs[COST_PER_SIDE]), rules, edges, n_m)
    ).assign(family="M")
    for c in SENSITIVITY_COSTS:
        rows = score_family_m(feats, cohort["opened_at"], ret(outs[c]), rules, edges, n_m)
        trials[f"m_cost_{c}"] = [r["m"] for r in rows]
    return trials


def _finish(
    run_dir: Path, trials: pd.DataFrame, n_m: int, primary: Outcomes, split: FallbackSplit
) -> None:
    """Write trials.parquet, results.json and summary.md."""
    trials.to_parquet(run_dir / "trials.parquet", index=False)
    proposal = propose([], _rule_scores(trials))
    results = {
        "labels": {"M": trials["label"].value_counts().to_dict()},
        "proposal": None if proposal is None else proposal.__dict__,
        "outcome_exclusions": primary.exclusions,
        "q2g_digest": primary.digest,
        "fallback_excluded": len(split.fallback_ids),
        "fallback_partial_diagnostic": split.partial,
        "n": {"M": n_m},
        "limits": list(LIMITS),
    }
    _write_json(run_dir / "results.json", results)
    (run_dir / "summary.md").write_text(_summary(results), encoding="utf-8")


def _summary(results: Mapping) -> str:
    """Plain-text summary carrying the no-evidence boundary and the stated limits."""
    lines = [
        "# Family M second pass: net outcome derived from gross pnl (amendment A1)",
        "",
        "No result here is evidence of an edge. The hurdle sqrt(2 ln N) is a heuristic with no",
        "calibrated error rate. Macro inputs are lagged historical proxies.",
        "",
        *[f"- {x}" for x in results["limits"]],
        "",
        f"N: {results['n']}",
        f"Labels: {results['labels']}",
        f"Proposal (motivation for a separate forward-only preregistration only): {results['proposal']}",
        f"Outcome exclusions: {results['outcome_exclusions']}",
        f"Fallback rows excluded: {results['fallback_excluded']}"
        f" (partial matches kept: {results['fallback_partial_diagnostic']})",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family-m-pass2-from", type=Path, required=True, dest="pass1_dir")
    ap.add_argument("--history-dir", type=Path, required=True)
    ap.add_argument("--macro", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--code-commit", required=True)
    a = ap.parse_args(argv)
    cfg = Pass2Config(a.pass1_dir, a.history_dir, a.macro, a.out_root, a.code_commit)
    print(execute_family_m_pass2(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
