"""Orchestrator: one pass of the frozen grammar (plan §6-§7). Exit 0 on completion, whatever the labels.

Order: inputs -> cohorts -> trade metadata -> N per family -> manifest (before any scoring) ->
outcomes -> scoring -> trials.parquet, results.json, summary.md.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from tools.stat_combos.clock import P_START, T_END, available_bars, to_dense_grid
from tools.stat_combos.conditions import (
    P_DIMS,
    P_HORIZONS,
    P_MAX_SIZE,
    PRICE_TERCILE_MIN,
    PRICE_TERCILE_WINDOW,
    enumerate_rules,
    tercile_bins,
    trial_count,
)
from tools.stat_combos.family_m import M_K, M_MAX_SIZE, encode_features, score_family_m
from tools.stat_combos.panel import (
    COVERAGE_MIN,
    coverage,
    macro_condition_bins,
    product_frame,
)
from tools.stat_combos.scoring import RuleScore, hurdle, propose
from tools.stat_combos.search import Panel, build_panel, score_rules
from tools.stat_combos.snapshot import (
    M_START,
    Metadata,
    SnapshotError,
    backup_db,
    inside_repo,
    load_metadata,
    load_outcomes,
    query_digests,
)
from tools.stat_combos.stats_macro import macro_statistics
from tools.stat_combos.stats_price import realised_vol

P_K = 6
P_MIN_TOTAL = 300
P_MIN_PER_FOLD = 30
COST_PER_SIDE = 0.006
SENSITIVITY_COSTS = (0.004, 0.002)
DESCRIPTIVE = ("BTC-USD", "ETH-USD")
TOP_DESCRIPTIVE = 20


@dataclass(frozen=True)
class RunConfig:
    history_dir: Path
    macro_path: Path
    db_path: Path
    out_root: Path
    code_commit: str
    dims: Mapping[str, int] = field(default_factory=lambda: dict(P_DIMS))
    horizons: tuple[int, ...] = P_HORIZONS
    max_size: int = P_MAX_SIZE


def execute(cfg: RunConfig) -> Path:
    """Run the pass and return the run directory. Raises SnapshotError for an unsafe output root."""
    run_dir = _run_dir(cfg.out_root)
    log = run_dir / "run_log.jsonl"
    history = _load_grids(cfg.history_dir)
    if "BTC-USD" not in history.grids:
        raise ValueError(f"BTC-USD history missing or invalid: {history.rejected.get('BTC-USD')}")
    grids = history.grids
    cohort = _cohort(grids)
    macro_bytes = cfg.macro_path.read_bytes()
    macro_digest = hashlib.sha256(macro_bytes).hexdigest()
    macro_bins = macro_condition_bins(macro_statistics(pd.read_parquet(io.BytesIO(macro_bytes))))
    frames = {p: product_frame(grids[p], grids["BTC-USD"], macro_bins) for p in cohort}
    panel = family_p_panel(frames, cfg)
    copy = backup_db(cfg.db_path, run_dir)
    meta = load_metadata(copy, M_START, T_END.to_pydatetime())
    feats, m_dims, m_codes = encode_features(meta.cohort, _vol_bins(grids, meta.cohort), macro_bins)
    n_p = trial_count(cfg.dims, cfg.max_size, cfg.horizons)
    n_m = trial_count(m_dims, M_MAX_SIZE, (0,))
    manifest = _manifest(cfg, cohort, history, macro_digest, meta, m_dims, m_codes, n_p, n_m, copy)
    _write_json(run_dir / "manifest.json", manifest)
    _log(log, "MANIFEST_WRITTEN", n_p=n_p, n_m=n_m)
    outcomes = load_outcomes(copy, meta.cohort["id"].tolist())
    _log(log, "OUTCOMES_LOADED", rows=len(outcomes.frame), exclusions=outcomes.exclusions)
    p_rows = score_rules(
        panel,
        enumerate_rules(cfg.dims, cfg.max_size),
        cfg.horizons,
        n_p,
        P_MIN_TOTAL,
        P_MIN_PER_FOLD,
    )
    _log(log, "P_SCORED", trials=len(p_rows))
    ret = (
        meta.cohort[["id"]].merge(outcomes.frame, on="id", how="left")["ret"].to_numpy(dtype=float)
    )
    edges_m = pd.date_range(M_START, T_END.to_pydatetime(), periods=M_K + 1)
    m_rows = score_family_m(
        feats, meta.cohort["opened_at"], ret, enumerate_rules(m_dims, M_MAX_SIZE), edges_m, n_m
    )
    _log(log, "M_SCORED", trials=len(m_rows))
    _finish(
        run_dir, cfg, frames, p_rows, m_rows, n_p, n_m, panel, outcomes.exclusions, outcomes.digest
    )
    _log(log, "DONE")
    return run_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history-dir", type=Path, required=True)
    ap.add_argument("--macro", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--code-commit", required=True)
    a = ap.parse_args(argv)
    run_dir = execute(RunConfig(a.history_dir, a.macro, a.db, a.out_root, a.code_commit))
    print(run_dir)
    return 0


def family_p_panel(frames: Mapping[str, pd.DataFrame], cfg: RunConfig) -> Panel:
    """The family-P panel: six blocks of [P_START, T_END), 0.6 % per side, universal warm-up of
    PRICE_TERCILE_WINDOW slots after each product's first bar."""
    return build_panel(
        frames,
        list(cfg.dims),
        cfg.horizons,
        pd.date_range(P_START, T_END, periods=P_K + 1),
        COST_PER_SIDE,
        warmup=PRICE_TERCILE_WINDOW,
    )


def condition_meff(
    panel: Panel, dims: Sequence[str], sample: int = 200_000, seed: int = 0
) -> float:
    """Diagnostic only: Nyholt effective number of condition indicators over sampled eligible slots."""
    idx = np.flatnonzero(panel.eligible)
    if idx.size == 0:
        return math.nan
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(sample, idx.size), replace=False)
    cols = []
    for d in dims:
        b = panel.bins[d][idx]
        for level in range(int(b.max()) + 1):
            col = (b == level).astype(float)
            if col.std() > 0:
                cols.append(col)
    if len(cols) < 2:
        return float(len(cols))
    lam = np.linalg.eigvalsh(np.corrcoef(np.vstack(cols)))
    m = len(cols)
    return float(1 + (m - 1) * (1 - np.var(lam, ddof=1) / m))


def _run_dir(out_root: Path) -> Path:
    """New timestamped run directory outside the repository."""
    root = Path(out_root).resolve()
    if inside_repo(root):
        raise SnapshotError(f"output inside the repository: {root}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"stat_combos_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


@dataclass(frozen=True)
class LoadedHistory:
    grids: dict[str, pd.DataFrame]
    rejected: dict[str, str]
    digests: dict[str, str]


def _load_grids(history_dir: Path) -> LoadedHistory:
    """Every product's bars, cut at T_END by availability, on a dense hourly grid.

    Each file is read once; its SHA-256 is taken from the same bytes that are parsed, and every file
    read is hashed (cohort determination reads them all). Source order is validated as stored: a file
    whose starts are not strictly increasing, or not on the hour, is rejected with reason
    'invalid_source_order' and never repaired.
    """
    grids, rejected, digests = {}, {}, {}
    for path in sorted(Path(history_dir).glob("*.parquet")):
        data = path.read_bytes()
        digests[str(path)] = hashlib.sha256(data).hexdigest()
        df = pd.read_parquet(
            io.BytesIO(data), columns=["start", "open", "high", "low", "close", "volume"]
        )
        df["start"] = pd.to_datetime(df["start"], unit="s", utc=True)
        try:
            bars = available_bars(df, T_END)
            grid = to_dense_grid(bars)
        except ValueError:
            rejected[path.stem] = "invalid_source_order"
            continue
        if len(grid):
            grids[path.stem] = grid
    return LoadedHistory(grids, rejected, digests)


def _cohort(grids: Mapping[str, pd.DataFrame]) -> list[str]:
    """Products covering [P_START, T_END) with at most 1% absent bars (bar presence only)."""
    return sorted(p for p, g in grids.items() if coverage(g, P_START, T_END) >= COVERAGE_MIN)


def _vol_bins(grids: Mapping[str, pd.DataFrame], cohort: pd.DataFrame) -> dict[str, pd.Series]:
    """rvol_24 tercile bins indexed by bar start, for every product with trades and a history file."""
    out = {}
    for p in sorted(set(cohort["product_id"])):
        g = grids.get(p)
        if g is None:
            continue
        bins = tercile_bins(realised_vol(g["close"], 24), PRICE_TERCILE_WINDOW, PRICE_TERCILE_MIN)
        out[p] = pd.Series(bins.to_numpy(), index=g["start"])
    return out


def _manifest(
    cfg: RunConfig,
    cohort: Sequence[str],
    history: LoadedHistory,
    macro_digest: str,
    meta: Metadata,
    m_dims: Mapping[str, int],
    m_codes: Mapping[str, list[str]],
    n_p: int,
    n_m: int,
    copy: Path,
) -> dict:
    """Inputs, cohorts, digests and N per family, written before any scoring."""
    return {
        "type": "stat_combos_manifest",
        "code_commit": cfg.code_commit,
        "t_end": T_END.isoformat(),
        "p_start": P_START.isoformat(),
        "m_start": M_START.isoformat(),
        "inputs": {**history.digests, str(cfg.macro_path): macro_digest},
        "rejected_histories": history.rejected,
        "snapshot": {
            "file_sha256": _sha(copy),
            "queries": query_digests(),
            "q1_digest": meta.digest,
            "q1_rows": meta.q1_rows,
            "eligible": len(meta.cohort),
            "exclusions": meta.exclusions,
        },
        "family_p": {
            "cohort": list(cohort),
            "dims": dict(cfg.dims),
            "horizons": list(cfg.horizons),
            "max_size": cfg.max_size,
            "n": n_p,
            "hurdle": hurdle(n_p),
            "k": P_K,
            "min_total": P_MIN_TOTAL,
            "min_per_fold": P_MIN_PER_FOLD,
            "cost_per_side": COST_PER_SIDE,
        },
        "family_m": {
            "dims": m_dims,
            "codes": m_codes,
            "max_size": M_MAX_SIZE,
            "n": n_m,
            "hurdle": hurdle(n_m),
            "k": M_K,
        },
        "n_total": n_p + n_m,
        "products_seen": len(history.digests),
    }


def _finish(
    run_dir: Path,
    cfg: RunConfig,
    frames: Mapping[str, pd.DataFrame],
    p_rows: list[dict],
    m_rows: list[dict],
    n_p: int,
    n_m: int,
    panel: Panel,
    out_excl: Mapping[str, int],
    out_digest: str,
) -> None:
    """Write trials, sensitivities, the proposal, descriptive BTC/ETH rows and the summary."""
    p = pd.DataFrame(p_rows).assign(family="P")
    for c in SENSITIVITY_COSTS:
        p[f"m_cost_{c}"] = p["m"] + 2 * (math.log1p(-c) - math.log1p(-COST_PER_SIDE))
    m = pd.DataFrame(m_rows).assign(family="M")
    trials = pd.concat([p, m], ignore_index=True)
    trials.to_parquet(run_dir / "trials.parquet", index=False)
    proposal = propose(_rule_scores(p), _rule_scores(m))
    desc = _descriptive(frames, cfg, p, proposal)
    results = {
        "labels": {
            f: trials[trials.family == f]["label"].value_counts().to_dict() for f in ("P", "M")
        },
        "proposal": None if proposal is None else proposal.__dict__,
        "descriptive_btc_eth": desc,
        "outcome_exclusions": out_excl,
        "q2_digest": out_digest,
        "condition_meff_diagnostic": condition_meff(panel, list(cfg.dims)),
        "n": {"P": n_p, "M": n_m, "total": n_p + n_m},
    }
    _write_json(run_dir / "results.json", results)
    (run_dir / "summary.md").write_text(_summary(results), encoding="utf-8")


def _rule_scores(df: pd.DataFrame) -> list[RuleScore]:
    """RuleScore records for the proposal policy."""
    return [
        RuleScore(r.rule, int(r.n_conditions), int(r.h), r.family, r.label, float(r.score))
        for r in df.itertuples()
    ]


def _descriptive(
    frames: Mapping[str, pd.DataFrame],
    cfg: RunConfig,
    p: pd.DataFrame,
    proposal: Optional[RuleScore],
) -> list[dict]:
    """BTC/ETH-only rows (no gate) for the proposal and the top CANDIDATE trials."""
    sub = {k: v for k, v in frames.items() if k in DESCRIPTIVE}
    if not sub:
        return []
    top = p[p.label == "CANDIDATE"].sort_values("score", ascending=False).head(TOP_DESCRIPTIVE)
    wanted = list(
        dict.fromkeys(
            ([proposal.rule] if proposal and proposal.family == "P" else []) + top["rule"].tolist()
        )
    )
    if not wanted:
        return []
    rules = [tuple((c.split("=")[0], int(c.split("=")[1])) for c in r.split("&")) for r in wanted]
    panel = family_p_panel(sub, cfg)
    rows = score_rules(panel, rules, cfg.horizons, 2, 1, 1)
    return [{**r, "label": "DESCRIPTIVE"} for r in rows]


def _summary(results: dict) -> str:
    """Plain-text summary; carries the no-evidence boundary."""
    lines = [
        "# Statistic-combination search: one-pass heuristic idea generator",
        "",
        "No result here is evidence of an edge. The hurdle sqrt(2 ln N) is a heuristic with no",
        "calibrated error rate. Family P is survivor-conditioned (today's listing). Macro inputs are",
        "lagged historical proxies; point-in-time availability is unverified.",
        "",
        f"N: {results['n']}",
        f"Labels: {results['labels']}",
        f"Proposal (motivation for a separate forward-only preregistration only): {results['proposal']}",
        f"Outcome exclusions (family M): {results['outcome_exclusions']}",
        f"Condition M_eff (diagnostic only): {results['condition_meff_diagnostic']}",
    ]
    return "\n".join(lines) + "\n"


def _sha(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, doc: dict) -> None:
    """Write JSON once; refuses to overwrite."""
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True, default=str)


def _log(path: Path, event: str, **fields: object) -> None:
    """Append one JSON event line with a UTC timestamp."""
    rec = {"t": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
