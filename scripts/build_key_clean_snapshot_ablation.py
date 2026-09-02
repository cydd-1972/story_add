from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "outputs" / "opus_writer_2x2" / "final_round2" / "refine_v2_coverage_chain"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "opus_round2_key_clean_ablation" / "snapshots"
DEFAULT_SOURCE_MODEL = "claude-opus-4-7"
DEFAULT_JOBS = [
    "locomo_conv1",
    "locomo_conv2",
    "halumem_user0",
    "halumem_user1",
    "story_trace1",
    "story_trace3",
]

TAG_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")

from memory_system.benchmark_runner import read_result_rows  # noqa: E402
from memory_system.models import MemoryChild, MemoryData, MemoryRecord  # noqa: E402
from memory_system.store import MemoryStore  # noqa: E402
from scripts.postprocess_round2_keys import (  # noqa: E402
    derive_predicate_key,
    normalize_bucket_type,
    normalize_key_atom,
    normalize_kind,
    normalize_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build Round2 Opus final-store snapshots with cleaned bucket/fact keys, "
            "without writer validity/kind tags, for downstream QA ablation."
        )
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--jobs", default=",".join(DEFAULT_JOBS))
    parser.add_argument("--source-model", default=DEFAULT_SOURCE_MODEL)
    parser.add_argument("--drop-status", action="store_true", help="Also remove the [status=...] tag from child text.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    if output_root.exists() and args.force:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    jobs = [item.strip() for item in args.jobs.split(",") if item.strip()]
    manifest: dict[str, Any] = {
        "version": "opus_round2_key_clean_ablation_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(args.input_root.resolve()),
        "output_root": str(output_root),
        "source_model": args.source_model,
        "jobs": {},
        "transform": {
            "validity": "removed from child text",
            "kind": "removed from child text; still used internally to infer a normalized fact_key",
            "bucket_key": "normalized to a single atom by replacing dot/path separators with underscores; no semantic alias merge",
            "fact_key": "rewritten as a two-layer domain.slot key",
            "status": "removed from child text" if args.drop_status else "kept and normalized because it describes assertion/source mode",
            "content_dedup": "exact duplicate child rows within merged parents are collapsed conservatively",
        },
    }

    for job in jobs:
        source_dir = source_run_dir(args.input_root.resolve(), job, args.source_model)
        target_dir = output_root / job
        if target_dir.exists():
            if args.force:
                shutil.rmtree(target_dir)
            else:
                raise FileExistsError(f"{target_dir} exists; pass --force to rebuild")
        target_dir.mkdir(parents=True, exist_ok=True)
        row = load_final_store_row(source_dir)
        source_store = MemoryStore.from_dict(row["store"])
        clean_store, stats = transform_store(source_store, dataset_id=dataset_id_for_job(job), include_status=not args.drop_status)
        clean_row = dict(row)
        clean_row["type"] = "final_store"
        clean_row["mode"] = "key_clean_ablation"
        clean_row["source_run_dir"] = str(source_dir)
        clean_row["postprocess_version"] = manifest["version"]
        clean_row["store"] = clean_store.to_dict()
        write_jsonl(target_dir / "add_snapshot.jsonl", [clean_row])
        add_legacy_alias(target_dir / "add_snapshot.json", "add_snapshot.jsonl")
        write_json(target_dir / "transform_report.json", stats)
        manifest["jobs"][job] = {
            "source_run_dir": str(source_dir),
            "snapshot_run_dir": str(target_dir),
            **stats,
        }

    write_json(output_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def source_run_dir(input_root: Path, job: str, source_model: str) -> Path:
    path = input_root / job / "memory_only" / source_model / job
    if not (path / "add_snapshot.jsonl").exists() and not (path / "add_snapshot.json").exists():
        raise FileNotFoundError(f"missing Round2 snapshot for {job}: {path}")
    return path


def load_final_store_row(run_dir: Path) -> dict[str, Any]:
    for row in reversed(read_result_rows(run_dir / "add_snapshot.json")):
        if row.get("type") in {"final_store", "reused_final_store"} and isinstance(row.get("store"), dict):
            return row
    raise RuntimeError(f"final_store row not found in {run_dir}")


def dataset_id_for_job(job: str) -> str:
    if job.startswith("locomo"):
        return "locomo"
    if job.startswith("halumem"):
        return "halumem"
    if job.startswith("story"):
        return "novel"
    return job


def transform_store(store: MemoryStore, dataset_id: str, include_status: bool = True) -> tuple[MemoryStore, dict[str, Any]]:
    parent_map: dict[tuple[str, str], MemoryRecord] = {}
    duplicate_children = 0
    tag_counts: Counter[str] = Counter()
    bucket_key_changes: Counter[str] = Counter()
    fact_key_domains: Counter[str] = Counter()

    for parent in store.memories:
        bucket_type = normalize_bucket_type(parent.data.bucket_type)
        subject_key = clean_subject_key(parent.data.bucket_key)
        if subject_key != parent.data.bucket_key:
            bucket_key_changes["changed"] += 1
        else:
            bucket_key_changes["unchanged"] += 1

        key = (bucket_type, subject_key)
        target = parent_map.get(key)
        if target is None:
            target = MemoryRecord(
                id=stable_parent_id(bucket_type, subject_key),
                data=MemoryData(bucket_type=bucket_type, bucket_key=subject_key, action="ADD", content=[]),
            )
            parent_map[key] = target

        existing_child_keys = {
            child_identity(child.text, child.source_ids, child.anchor_time, child.resolved_time)
            for child in target.data.content
        }
        for child in parent.data.content:
            tags, body = parse_tagged_text(child.text)
            tag_counts.update(tags.keys())
            kind = normalize_kind(tags.get("kind", ""), bucket_type, body)
            status = normalize_status(tags.get("status", ""), kind, body)
            raw_fact_key = tags.get("fact_key", "")
            fact_key, _flags = derive_predicate_key(
                raw_fact_key=raw_fact_key,
                raw_bucket_key=parent.data.bucket_key,
                subject_key=subject_key,
                bucket_type=bucket_type,
                kind=kind,
                text=body,
            )
            fact_key_domains[fact_key.split(".", 1)[0]] += 1
            if include_status:
                clean_text = f"[fact_key={fact_key}] [status={status}] :: {body}".strip()
            else:
                clean_text = f"[fact_key={fact_key}] :: {body}".strip()
            new_child = MemoryChild(
                id=stable_child_id(bucket_type, subject_key, fact_key, child.source_ids, body),
                text=clean_text,
                source_ids=list(child.source_ids),
                anchor_time=child.anchor_time,
                resolved_time=child.resolved_time,
            )
            identity = child_identity(new_child.text, new_child.source_ids, new_child.anchor_time, new_child.resolved_time)
            if identity in existing_child_keys:
                duplicate_children += 1
                continue
            existing_child_keys.add(identity)
            target.data.content.append(new_child)

    clean_store = MemoryStore(memories=list(parent_map.values()), sources=dict(store.sources))
    clean_children = sum(len(parent.data.content) for parent in clean_store.memories)
    original_children = sum(len(parent.data.content) for parent in store.memories)
    return clean_store, {
        "original_parent_count": len(store.memories),
        "clean_parent_count": len(clean_store.memories),
        "original_child_count": original_children,
        "clean_child_count": clean_children,
        "duplicate_children_removed": duplicate_children,
        "tag_counts_seen": dict(tag_counts.most_common()),
        "bucket_key_changes": dict(bucket_key_changes),
        "fact_key_domains": dict(fact_key_domains.most_common()),
        "include_status": include_status,
        "sample_before_after": sample_before_after(store, clean_store),
    }


def clean_subject_key(bucket_key: str) -> str:
    cleaned = normalize_key_atom(bucket_key)
    if cleaned == "speakera":
        return "player_protagonist"
    if cleaned == "speakerb":
        return "story_event"
    return cleaned or "unknown_subject"


def parse_tagged_text(text: str) -> tuple[dict[str, str], str]:
    tags = {match.group(1).strip(): match.group(2).strip() for match in TAG_RE.finditer(text)}
    if "::" in text:
        body = text.split("::", 1)[1].strip()
    else:
        body = TAG_RE.sub("", text).strip()
    return tags, body


def child_identity(text: str, source_ids: list[str], anchor_time: str, resolved_time: str) -> tuple[Any, ...]:
    return (" ".join(text.split()), tuple(source_ids), anchor_time, resolved_time)


def stable_parent_id(bucket_type: str, subject_key: str) -> str:
    import hashlib

    digest = hashlib.sha1(f"{bucket_type}|{subject_key}".encode("utf-8")).hexdigest()[:24]
    return f"parent_{digest}"


def stable_child_id(bucket_type: str, subject_key: str, fact_key: str, source_ids: list[str], text: str) -> str:
    import hashlib

    payload = "|".join([bucket_type, subject_key, fact_key, ",".join(source_ids), " ".join(text.split())])
    return f"child_{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:24]}"


def sample_before_after(store: MemoryStore, clean_store: MemoryStore) -> list[dict[str, Any]]:
    before = []
    for parent in store.memories[:3]:
        for child in parent.data.content[:2]:
            before.append(
                {
                    "bucket_type": parent.data.bucket_type,
                    "bucket_key": parent.data.bucket_key,
                    "text": child.text,
                }
            )
    after = []
    for parent in clean_store.memories[:3]:
        for child in parent.data.content[:2]:
            after.append(
                {
                    "bucket_type": parent.data.bucket_type,
                    "bucket_key": parent.data.bucket_key,
                    "text": child.text,
                }
            )
    return [{"before": b, "after": a} for b, a in zip(before, after)]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def add_legacy_alias(alias: Path, target_name: str) -> None:
    if alias.exists() or alias.is_symlink():
        alias.unlink()
    alias.symlink_to(target_name)


if __name__ == "__main__":
    main()
