"""Deduplicate verified legacy result triplets without breaking old paths.

Only completed runs whose three legacy files have identical SHA-256 digests are
eligible. The evaluation-metrics path remains the physical file and the two
search-result paths become hard links to it, so old readers continue to work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_system.benchmark_runner import is_completed_run


TRIPLET = (
    "search_results.json",
    "search_results_answerhistory.json",
    "evaluation_metrics_answerhistory.json",
)
CANONICAL = "evaluation_metrics_answerhistory.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_file(path: Path, target: Path) -> bool:
    try:
        return os.path.samestat(path.stat(), target.stat())
    except OSError:
        return False


def _replace_with_hard_link(path: Path, target: Path) -> bool:
    if _same_file(path, target):
        return False
    temporary = path.with_name(f".{path.name}.dedupe-tmp")
    temporary.unlink(missing_ok=True)
    os.link(target, temporary)
    os.replace(temporary, path)
    return True


def _candidate(run_dir: Path) -> dict[str, Any]:
    paths = [run_dir / name for name in TRIPLET]
    if not all(path.is_file() and not path.is_symlink() for path in paths):
        return {"run_dir": str(run_dir), "status": "skip_non_regular_or_missing"}
    if not is_completed_run(run_dir):
        return {"run_dir": str(run_dir), "status": "skip_incomplete"}
    digests = {path.name: _sha256(path) for path in paths}
    if len(set(digests.values())) != 1:
        return {"run_dir": str(run_dir), "status": "skip_different_content", "digests": digests}
    canonical = run_dir / CANONICAL
    aliases = [path for path in paths if path.name != CANONICAL]
    reclaimable = sum(path.stat().st_size for path in aliases if not _same_file(path, canonical))
    return {
        "run_dir": str(run_dir),
        "status": "eligible",
        "digest": digests[CANONICAL],
        "bytes_per_file": canonical.stat().st_size,
        "reclaimable_bytes": reclaimable,
        "already_linked": all(_same_file(path, canonical) for path in aliases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely deduplicate exact legacy result triplets.")
    parser.add_argument("--root", required=True, help="Completed-output root to inspect, relative to project root is allowed.")
    parser.add_argument("--apply", action="store_true", help="Replace eligible duplicate files with hard links.")
    parser.add_argument("--report", help="JSON audit report path; default is <root>/dedupe_audit.json.")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    if not root.is_dir() or root == ROOT:
        raise SystemExit(f"refusing unsafe root: {root}")

    run_dirs = sorted({path.parent for path in root.rglob(TRIPLET[0])})
    records = [_candidate(run_dir) for run_dir in run_dirs]
    applied = 0
    if args.apply:
        for record in records:
            if record["status"] != "eligible":
                continue
            run_dir = Path(record["run_dir"])
            target = run_dir / CANONICAL
            for name in TRIPLET:
                if name != CANONICAL and _replace_with_hard_link(run_dir / name, target):
                    applied += 1

    summary = {
        "root": str(root),
        "created_at": time.time(),
        "mode": "apply" if args.apply else "dry_run",
        "runs_examined": len(records),
        "eligible_runs": sum(record["status"] == "eligible" for record in records),
        "reclaimable_bytes": sum(int(record.get("reclaimable_bytes", 0)) for record in records),
        "links_replaced": applied,
        "records": records,
    }
    report = Path(args.report) if args.report else root / "dedupe_audit.json"
    if not report.is_absolute():
        report = ROOT / report
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, ensure_ascii=False))
    print(f"audit_report={report}")


if __name__ == "__main__":
    main()
