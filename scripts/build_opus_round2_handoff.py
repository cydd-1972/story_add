#!/usr/bin/env python3
"""Build a compact, reviewable handoff bundle for Opus Round 2 writes."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "opus_round2_handoff"
RUN_ROOT = ROOT / "outputs" / "opus_writer_2x2" / "final_round2"
SCHEME = "refine_v2_coverage_chain"
MODEL = "claude-opus-4-7"
OPUS_ANSWER_ROOT = ROOT / "outputs" / "opus_answer_snapshot_round2"
JOBS = (
    "locomo_conv1",
    "locomo_conv2",
    "halumem_user0",
    "halumem_user1",
    "story_trace1",
    "story_trace3",
    "story_trace5",
    "story_trace6",
)
DATASET_LABEL = {
    "locomo_conv1": "LoCoMo",
    "locomo_conv2": "LoCoMo",
    "halumem_user0": "HaluMem",
    "halumem_user1": "HaluMem",
    "story_trace1": "Interactive novel",
    "story_trace3": "Interactive novel",
    "story_trace5": "Interactive novel",
    "story_trace6": "Interactive novel",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_model_output(raw: str) -> tuple[list[dict[str, Any]], str | None]:
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("```"))
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return [], f"{exc.msg} at line {exc.lineno}, column {exc.colno}"
    facts = payload.get("facts")
    if not isinstance(facts, list):
        return [], "response has no facts array"
    return [fact for fact in facts if isinstance(fact, dict)], None


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalized_bucket(fact: dict[str, Any]) -> str:
    bucket_for_kind = {
        "profile": "profile",
        "current_state": "timeline",
        "transition": "timeline",
        "event": "timeline",
        "plan": "timeline",
        "attempt": "timeline",
        "list": "list",
        "relationship": "relationship",
        "preference": "preference",
        "habit": "preference",
        "evidence": "evidence",
        "observation": "evidence",
        "rule": "evidence",
    }
    kind = str(fact.get("kind", "evidence"))
    return bucket_for_kind.get(kind, str(fact.get("bucket_type", "evidence")))


def build_final_memory_view(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    children: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        for fact in record["facts"]:
            raw_bucket_type = str(fact.get("bucket_type", "evidence"))
            bucket_type = normalized_bucket(fact)
            bucket_key = str(fact.get("bucket_key", "topic"))
            fact_key = str(fact.get("fact_key", "")) or f"text:{normalized_text(str(fact.get('text', '')))}"
            key = (bucket_type, bucket_key, fact_key)
            source_ids = [str(value) for value in fact.get("source_ids", [])]
            previous = children.get(key)
            merged_sources = source_ids
            first_unit = record["unit_id"]
            write_count = 1
            if previous:
                merged_sources = list(dict.fromkeys(previous["source_ids"] + source_ids))
                first_unit = previous["first_unit_id"]
                write_count = previous["write_count"] + 1
            children[key] = {
                "memory_key": "::".join(key),
                "parent_key": f"{bucket_type}::{bucket_key}",
                "bucket_type": bucket_type,
                "raw_bucket_type": raw_bucket_type,
                "bucket_key": bucket_key,
                "fact_key": fact_key,
                "kind": fact.get("kind"),
                "status": fact.get("status"),
                "validity": fact.get("validity"),
                "text": fact.get("text"),
                "source_ids": merged_sources,
                "first_unit_id": first_unit,
                "last_unit_id": record["unit_id"],
                "write_count": write_count,
            }
    return sorted(children.values(), key=lambda row: (row["bucket_type"], row["bucket_key"], row["fact_key"]))


def copy_qa_artifacts(source_dir: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("qa_results.jsonl", "evidence_catalog.jsonl", "score_summary_answerhistory.json"):
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="replace only the generated handoff directory")
    args = parser.parse_args()
    if OUTPUT.exists() and args.force:
        shutil.rmtree(OUTPUT)
    if (OUTPUT / "manifest.json").exists():
        raise SystemExit(f"Refusing to overwrite completed handoff directory: {OUTPUT}")

    (OUTPUT / "prompts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        RUN_ROOT / "_prompt_variants" / SCHEME / "coordinated_bucket_prompt.txt",
        OUTPUT / "prompts" / "round2_writer_prompt.txt",
    )
    shutil.copy2(RUN_ROOT / "scheme_manifest.json", OUTPUT / "prompts" / "scheme_manifest.json")

    manifest: dict[str, Any] = {
        "bundle": "Opus Round 2 writer handoff",
        "writer_model": MODEL,
        "scheme": SCHEME,
        "retrieval": "dense",
        "downstream_mode": "memory_only",
        "jobs": [],
        "notes": [
            "writer_records contain the complete model prompt, raw response, and parsed flat facts for each session",
            "canonical_memory_view is reconstructed by last-write-wins on bucket_type + bucket_key + fact_key",
            "runtime UUID parent/child ids are intentionally replaced by stable composite keys",
            "QA artifacts include both GPT-4o-mini Answer and Opus Answer runs",
        ],
    }
    all_records: list[dict[str, Any]] = []
    all_final_memories: list[dict[str, Any]] = []
    totals_by_bucket: Counter[str] = Counter()
    dataset_totals: dict[str, Counter[str]] = defaultdict(Counter)
    qa_scores: dict[str, Any] = {}

    for job in JOBS:
        add_dir = RUN_ROOT / SCHEME / job / "_shared_bucket_add" / MODEL / job
        downstream_dir = RUN_ROOT / SCHEME / job / "memory_only" / MODEL / job
        opus_answer_dir = OPUS_ANSWER_ROOT / job / MODEL / job

        trace_rows = [row for row in read_jsonl(add_dir / "llm_trace.jsonl") if row.get("stage") == "add"]
        snapshots = [row for row in read_jsonl(add_dir / "add_snapshot.jsonl") if row.get("unit_id")]
        if len(trace_rows) != len(snapshots):
            raise RuntimeError(f"{job}: {len(trace_rows)} add calls but {len(snapshots)} session snapshots")

        records: list[dict[str, Any]] = []
        parse_errors = 0
        fact_count = 0
        for trace, snapshot in zip(trace_rows, snapshots):
            facts, parse_error = parse_model_output(str(trace.get("output", "")))
            parse_errors += int(parse_error is not None)
            fact_count += len(facts)
            record = {
                "job": job,
                "dataset_group": DATASET_LABEL[job],
                "dataset": snapshot.get("dataset"),
                "conversation_id": snapshot.get("conversation_id"),
                "unit_id": snapshot.get("unit_id"),
                "unit_type": snapshot.get("unit_type"),
                "writer_model": MODEL,
                "scheme": SCHEME,
                "prompt": trace.get("prompt"),
                "raw_response": trace.get("output"),
                "facts": facts,
                "parse_error": parse_error,
                "api_error": trace.get("error"),
                "writer_elapsed_ms": trace.get("elapsed_ms"),
                "applied_operations": snapshot.get("applied_operations"),
                "pipeline_errors": snapshot.get("errors", []),
                "memory_parent_count_after_unit": snapshot.get("memory_parent_count"),
                "memory_child_count_after_unit": snapshot.get("memory_child_count"),
            }
            records.append(record)

        final_memories = build_final_memory_view(records)
        bucket_counts = Counter(memory["bucket_type"] for memory in final_memories)
        totals_by_bucket.update(bucket_counts)
        dataset_totals[DATASET_LABEL[job]].update(bucket_counts)
        write_jsonl(OUTPUT / "data" / "writer_records" / f"{job}.jsonl", records)
        write_jsonl(OUTPUT / "data" / "canonical_memory_view" / f"{job}.jsonl", final_memories)
        (OUTPUT / "data" / "add_stats").mkdir(parents=True, exist_ok=True)
        shutil.copy2(add_dir / "add_snapshot.jsonl", OUTPUT / "data" / "add_stats" / f"{job}.jsonl")
        copy_qa_artifacts(downstream_dir, OUTPUT / "data" / "qa" / "gpt4o_mini_answer" / job)
        copy_qa_artifacts(opus_answer_dir, OUTPUT / "data" / "qa" / "opus_answer" / job)

        four_o_score = json.loads((downstream_dir / "score_summary_answerhistory.json").read_text())
        opus_score = json.loads((opus_answer_dir / "score_summary_answerhistory.json").read_text())
        qa_scores[job] = {"gpt4o_mini_answer": four_o_score, "opus_answer": opus_score}

        checkpoint = json.loads((add_dir / "checkpoint.json").read_text())
        timings = checkpoint.get("timings", {})
        job_manifest = {
            "job": job,
            "dataset_group": DATASET_LABEL[job],
            "sessions": len(records),
            "model_facts_emitted": fact_count,
            "canonical_children": len(final_memories),
            "runtime_memory_parents": timings.get("memory_parents"),
            "runtime_memory_children": timings.get("memory_children"),
            "parse_errors": parse_errors,
            "pipeline_error_units": sum(bool(record["api_error"] or record["pipeline_errors"]) for record in records),
            "bucket_counts": dict(sorted(bucket_counts.items())),
            "qa": qa_scores[job],
        }
        manifest["jobs"].append(job_manifest)
        all_records.extend(records)
        all_final_memories.extend({"job": job, **memory} for memory in final_memories)

    write_json(OUTPUT / "data" / "qa_scores.json", qa_scores)
    manifest["totals"] = {
        "sessions": len(all_records),
        "model_facts_emitted": sum(len(record["facts"]) for record in all_records),
        "canonical_children": len(all_final_memories),
        "bucket_counts": dict(sorted(totals_by_bucket.items())),
        "dataset_bucket_counts": {
            dataset: dict(sorted(counts.items())) for dataset, counts in dataset_totals.items()
        },
    }

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in all_records:
        for fact in record["facts"]:
            by_dataset[record["dataset_group"]].append(
                {"job": record["job"], "unit_id": record["unit_id"], **fact}
            )
    samples: dict[str, list[dict[str, Any]]] = {}
    for dataset, facts in by_dataset.items():
        selected: list[dict[str, Any]] = []
        seen_buckets: set[str] = set()
        for fact in facts:
            bucket = str(fact.get("bucket_type"))
            if bucket in seen_buckets:
                continue
            selected.append(fact)
            seen_buckets.add(bucket)
        samples[dataset] = selected
    write_json(OUTPUT / "samples" / "representative_memories.json", samples)
    write_json(OUTPUT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
