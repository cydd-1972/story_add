#!/usr/bin/env python3
"""Validate frozen inputs, and optionally validate a completed writer run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BUCKETS = {"profile", "timeline", "preference", "relationship", "evidence", "list"}
EXPECTED = {
    "locomo_conv1", "locomo_conv2", "halumem_user0", "halumem_user1",
    "story_trace1", "story_trace3", "story_trace5", "story_trace6",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_inputs() -> list[str]:
    errors: list[str] = []
    manifest = json.loads((ROOT / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    jobs = {row["job_id"]: row for row in manifest.get("jobs", [])}
    if set(jobs) != EXPECTED:
        errors.append(f"job IDs differ: missing={sorted(EXPECTED-set(jobs))}, extra={sorted(set(jobs)-EXPECTED)}")
    totals = {"unit_count": 0, "message_count": 0, "question_count": 0}
    for job_id, row in jobs.items():
        path = ROOT / row["file"]
        if not path.exists():
            errors.append(f"{job_id}: missing {path}")
            continue
        if digest(path) != row["sha256"]:
            errors.append(f"{job_id}: sha256 mismatch")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("job_id") != job_id:
            errors.append(f"{job_id}: embedded job_id mismatch")
        source_ids: list[str] = []
        for unit in data.get("units", []):
            if "memory_points" in unit.get("metadata", {}):
                errors.append(f"{job_id}/{unit.get('unit_id')}: memory_points leaked into writer data")
            for message in unit.get("messages", []):
                source_id = str(message.get("source_id", ""))
                if not source_id or not str(message.get("text", "")).strip():
                    errors.append(f"{job_id}/{unit.get('unit_id')}: empty source id or text")
                source_ids.append(source_id)
        if len(source_ids) != len(set(source_ids)):
            errors.append(f"{job_id}: duplicate source IDs")
        observed = {
            "unit_count": len(data.get("units", [])),
            "message_count": len(source_ids),
            "question_count": len(data.get("questions", [])),
        }
        for key, value in observed.items():
            totals[key] += value
            if value != row[key]:
                errors.append(f"{job_id}: {key} manifest={row[key]} actual={value}")
    if totals != manifest.get("totals"):
        errors.append(f"manifest totals={manifest.get('totals')} actual={totals}")
    for group in ("general", "story"):
        path = ROOT / "prompts" / group / "coordinated_bucket_prompt.txt"
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            errors.append(f"missing prompt: {path}")
    return errors


def validate_output_run(run_root: Path) -> list[str]:
    errors: list[str] = []
    if not run_root.exists():
        return [f"output run does not exist: {run_root}"]
    for job_id in sorted(EXPECTED):
        run_dir = run_root / job_id
        checkpoint_path = run_dir / "checkpoint.json"
        store_path = run_dir / "final_store.json"
        if not checkpoint_path.exists() or not store_path.exists():
            errors.append(f"{job_id}: missing completed checkpoint or final_store.json")
            continue
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        store = json.loads(store_path.read_text(encoding="utf-8"))
        if checkpoint.get("status") != "completed":
            errors.append(f"{job_id}: checkpoint status={checkpoint.get('status')}")
        unit_count = int(checkpoint.get("unit_count", 0))
        if int(checkpoint.get("next_unit_index", -1)) != unit_count:
            errors.append(f"{job_id}: incomplete unit offset")
        if len(list((run_dir / "sessions").glob("*.json"))) != unit_count:
            errors.append(f"{job_id}: session artifact count differs from {unit_count}")
        known_sources = set((store.get("sources") or {}).keys())
        parent_ids: set[str] = set()
        child_ids: set[str] = set()
        for parent in store.get("memories", []):
            parent_id = str(parent.get("id", ""))
            if not parent_id or parent_id in parent_ids:
                errors.append(f"{job_id}: missing/duplicate parent id {parent_id!r}")
            parent_ids.add(parent_id)
            data = parent.get("data") or {}
            if data.get("bucket_type") not in BUCKETS:
                errors.append(f"{job_id}: invalid bucket {data.get('bucket_type')!r}")
            for child in data.get("content", []):
                child_id = str(child.get("id", ""))
                if not child_id or child_id in child_ids:
                    errors.append(f"{job_id}: missing/duplicate child id {child_id!r}")
                child_ids.add(child_id)
                sources = child.get("source_ids") or []
                if not sources:
                    errors.append(f"{job_id}/{child_id}: no source_ids")
                missing = sorted(set(map(str, sources)) - known_sources)
                if missing:
                    errors.append(f"{job_id}/{child_id}: unknown source IDs {missing}")
        for session_path in (run_dir / "sessions").glob("*.json"):
            session = json.loads(session_path.read_text(encoding="utf-8"))
            if session.get("errors"):
                errors.append(f"{job_id}/{session_path.name}: recorded writer errors")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-run", type=Path)
    args = parser.parse_args()
    errors = validate_inputs()
    if args.output_run:
        errors.extend(validate_output_run(args.output_run.resolve()))
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    print(json.dumps({"ok": True, "input_jobs": 8, "output_run": str(args.output_run or "not_checked")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
