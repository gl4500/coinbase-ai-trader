"""Phase 3 universe driver — iterate (pid, horizon) pairs, write outputs.

Loads phase2 parquets, dispatches mine_profiles per (pid, horizon), and
writes profiles_h{h}.parquet + rule_paths_h{h}.json + mining_summary.md.

The ONLY module in Phase 3 that touches the filesystem.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import pyarrow.parquet as pq

BACKEND = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from tools.strategy_discovery.labels import CAUSAL_LABEL_VERSION, LABEL_VERSION  # noqa: E402
from tools.strategy_discovery.mine_profiles import (  # noqa: E402
    _FEATURE_COLUMNS,
    LeafProfile,
    require_label_version,
)
from tools.strategy_discovery.rule_contract import validate_bound_rule  # noqa: E402

_DEFAULT_HORIZONS = (1, 4, 24, 72, 168)
_SCHEMA_VERSION = 4  # records the campaign's explicitly pinned endpoint label model
_DEFAULT_PHASE2_DIR = Path(BACKEND) / "data" / "phase2"
_DEFAULT_OUTPUT_DIR = Path(BACKEND) / "data" / "phase3"


def pids_from_universe_json(universe_path: Path) -> List[str]:
    """Flatten {cohort: [pids]} into a deduplicated sorted pid list."""
    with open(universe_path, "r", encoding="utf-8") as f:
        cohorts = json.load(f)
    seen: set = set()
    for pids in cohorts.values():
        seen.update(pids)
    return sorted(seen)


def write_profile_parquet(
    profiles: List[LeafProfile],
    *,
    pid: str,
    horizon: int,
    output_path: Path,
) -> None:
    """Write a list of LeafProfile rows to parquet, adding pid + horizon + schema_version.

    Appends to the existing file if it exists (multiple pids land in same per-horizon file).
    Empty input does nothing. Missing, unsupported or mixed label provenance raises
    ValueError before writing; historical files are never inferred to use a version.
    """
    if not profiles:
        return
    version = require_label_version(profiles[0].label_version)
    if any(p.label_version != version for p in profiles):
        raise ValueError("mixed label_version values in profiles")
    existing = _checked_existing_profiles(output_path, version)
    rows = []
    for p in profiles:
        d = asdict(p)
        binding = d.pop("rule_binding")
        if binding is not None:
            validate_bound_rule(
                binding,
                pid=pid,
                horizon=int(horizon),
                profile_leaf_id=p.leaf_id,
                expected_digest=binding.get("digest"),
                feature_schema=list(_FEATURE_COLUMNS),
            )
        d["rule_digest"] = binding["digest"] if binding is not None else None
        d["rule_version"] = binding["version"] if binding is not None else "legacy_unverified"
        d["pid"] = pid
        d["horizon"] = int(horizon)
        d["schema_version"] = _SCHEMA_VERSION
        rows.append(d)
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if existing is not None:
        df = pd.concat([existing, df], ignore_index=True)
    df.to_parquet(output_path, compression="snappy", index=False)


from tools.strategy_discovery.mine_profiles import mine_profiles_for_pid_horizon  # noqa: E402


def _checked_existing_profiles(path: Path, version: str) -> pd.DataFrame | None:
    """Refuse to append into unversioned or differently versioned historical output."""
    if not path.exists():
        return None
    frame = pq.read_table(path).to_pandas()
    if (
        not {"schema_version", "label_version"}.issubset(frame.columns)
        or not frame["schema_version"].eq(_SCHEMA_VERSION).all()
        or not frame["label_version"].eq(version).all()
    ):
        raise ValueError(f"{path.name}: label_version provenance differs from campaign pin")
    return frame


def _preflight_campaign(
    pids: Sequence[str],
    phase2_dir: Path,
    output_dir: Path,
    horizons: Sequence[int],
    version: str,
) -> list[tuple[str, int, Path]]:
    """Return mining tasks only after all available inputs and old outputs match the pin."""
    tasks: list[tuple[str, int, Path]] = []
    for pid in pids:
        parquet_path = phase2_dir / f"{pid}.parquet"
        if not parquet_path.exists():
            continue
        sidecar = phase2_dir / f"{pid}.endpoints.json"
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{pid}: missing or invalid label_version sidecar") from exc
        if not isinstance(metadata, dict) or metadata.get("label_version") != version:
            raise ValueError(f"{pid}: label_version differs from campaign pin {version!r}")
        for h in horizons:
            tasks.append((pid, int(h), parquet_path))

    for path in output_dir.glob("profiles_h*.parquet"):
        _checked_existing_profiles(path, version)
    manifest_path = output_dir / "mining_campaign.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("label_version") != version
            or manifest.get("schema_version") != _SCHEMA_VERSION
        ):
            raise ValueError("existing campaign label_version differs from pin")
    return tasks


def mine_universe(
    *,
    universe_path: Path,
    phase2_dir: Path = _DEFAULT_PHASE2_DIR,
    output_dir: Path = _DEFAULT_OUTPUT_DIR,
    horizons: Sequence[int] = _DEFAULT_HORIZONS,
    device: str = "cuda",
    seed: int = 42,
    expected_label_version: str | None = None,
) -> Dict[int, List[LeafProfile]]:
    """Mine a homogeneous explicitly versioned campaign, returning profiles by horizon.

    Raise ValueError before mining or output writes for missing, mixed or mismatched
    input label-version headers or incompatible existing output provenance. Each
    miner still validates the complete publication against its source frame.
    """
    import time

    version = require_label_version(expected_label_version)
    pids = pids_from_universe_json(Path(universe_path))
    tasks = _preflight_campaign(pids, phase2_dir, output_dir, horizons, version)
    all_profiles: Dict[int, List[LeafProfile]] = {int(h): [] for h in horizons}
    rule_paths_per_horizon: Dict[int, Dict[str, dict]] = {int(h): {} for h in horizons}
    manifest_path = output_dir / "mining_campaign.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"schema_version": _SCHEMA_VERSION, "label_version": version}, indent=2),
        encoding="utf-8",
    )

    print(f"  total tasks: {len(tasks)}  device: {device}", flush=True)
    start_time = time.time()

    for idx, (pid, h, parquet_path) in enumerate(tasks, start=1):
        t0 = time.time()
        profiles = mine_profiles_for_pid_horizon(
            pid=pid,
            horizon=h,
            parquet_path=parquet_path,
            device=device,
            seed=seed,
            expected_label_version=version,
        )
        task_secs = time.time() - t0
        all_profiles[h].extend(profiles)
        if profiles:
            if any(p.label_version != version for p in profiles):
                raise ValueError(f"{pid}: returned profiles violate label_version campaign pin")
            write_profile_parquet(
                profiles,
                pid=pid,
                horizon=h,
                output_path=output_dir / f"profiles_h{h}.parquet",
            )
            for p in profiles:
                if p.rule_binding is not None:
                    rule_paths_per_horizon[h][f"{pid}__{p.leaf_id}"] = p.rule_binding
        elapsed = time.time() - start_time
        rate = idx / elapsed if elapsed > 0 else 0.0
        eta = (len(tasks) - idx) / rate if rate > 0 else 0.0
        print(
            f"  [{idx:3d}/{len(tasks)}] {pid:14s} h{h:3d}: "
            f"{len(profiles):3d} profiles  task={task_secs:5.0f}s  "
            f"elapsed={elapsed:6.0f}s  ETA={eta:6.0f}s",
            flush=True,
        )

    for h, paths in rule_paths_per_horizon.items():
        if paths:
            with open(output_dir / f"rule_paths_h{int(h)}.json", "w", encoding="utf-8") as f:
                json.dump(paths, f, indent=2)
    return all_profiles


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Mine Phase 3 profiles for a universe.")
    parser.add_argument(
        "--universe",
        default=str(
            Path(BACKEND).parent / "docs" / "superpowers" / "specs" / "2026-05-23-universe-50.json"
        ),
    )
    parser.add_argument("--phase2-dir", default=str(_DEFAULT_PHASE2_DIR))
    parser.add_argument("--output-dir", default=str(_DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--label-version", required=True, choices=[LABEL_VERSION, CAUSAL_LABEL_VERSION]
    )
    args = parser.parse_args(argv)
    profiles = mine_universe(
        universe_path=Path(args.universe),
        phase2_dir=Path(args.phase2_dir),
        output_dir=Path(args.output_dir),
        device=args.device,
        seed=args.seed,
        expected_label_version=args.label_version,
    )
    for h, plist in sorted(profiles.items()):
        print(f"  h{h}: {len(plist)} profiles", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
