from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from memory_system.benchmark_runner import read_result_rows
from memory_system.source_adapters import adapter_for_path
from scripts.run_write_ablation import JOBS


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize write-refinement runs without rerunning QA.")
    parser.add_argument("roots", nargs="+", help="One or more write-ablation output roots.")
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args()

    payload = {"roots": args.roots, "runs": []}
    for root_text in args.roots:
        payload["runs"].extend(_summarize_root(Path(root_text)))

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


def _summarize_root(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for checkpoint_path in sorted(root.rglob("checkpoint.json")):
        checkpoint = _read_json(checkpoint_path)
        timings = checkpoint.get("timings", {})
        mode = timings.get("mode")
        if mode not in {"memory_only", "mem_session", "session_via_mem"}:
            continue
        run_dir = checkpoint_path.parent
        score_path = run_dir / "score_summary_answerhistory.json"
        metrics_path = run_dir / "evaluation_metrics_answerhistory.json"
        if not score_path.exists() or not metrics_path.exists():
            continue
        job = str(timings.get("job"))
        shared_dir = Path(timings["shared_add_dir"])
        add = _add_summary(shared_dir)
        metrics = read_result_rows(metrics_path)
        runs.append(
            {
                "root": str(root),
                "scheme": timings.get("scheme"),
                "job": job,
                "mode": mode,
                "score": _read_json(score_path),
                "question_slices": _question_slices(job, metrics),
                "add": add,
                "qa_elapsed_seconds": round(float(timings.get("elapsed_ms", 0)) / 1000, 3),
                "run_dir": str(run_dir),
            }
        )
    return runs


def _add_summary(shared_dir: Path) -> dict[str, Any]:
    snapshots = read_result_rows(shared_dir / "add_snapshot.json")
    checkpoint = _read_json(shared_dir / "checkpoint.json")
    timings = checkpoint.get("timings", {})
    final = next((row for row in reversed(snapshots) if row.get("type") == "final_store"), None)
    units = [row for row in snapshots if row.get("unit_id")]
    errors = [error for row in units for error in row.get("errors", [])]
    error_types = Counter(_normalize_error(error.get("error", "")) for error in errors)
    bucket_parents: Counter[str] = Counter()
    bucket_children: Counter[str] = Counter()
    source_child_counts: Counter[str] = Counter()
    if final:
        for memory in final.get("store", {}).get("memories", []):
            bucket = str(memory.get("data", {}).get("bucket_type", "UNKNOWN"))
            children = memory.get("data", {}).get("content", [])
            bucket_parents[bucket] += 1
            bucket_children[bucket] += len(children)
            for child in children:
                for source_id in set(child.get("source_ids", [])):
                    source_child_counts[str(source_id)] += 1
    child_count = sum(bucket_children.values())
    bucket_count = len(timings.get("bucket_types", []))
    call_count = int(checkpoint.get("llm_trace_count") or (len(units) * bucket_count))
    duplicated_sources = [count for count in source_child_counts.values() if count > 1]
    return {
        "units": len(units),
        "parents": sum(bucket_parents.values()),
        "children": child_count,
        "children_per_unit": round(child_count / len(units), 3) if units else 0,
        "bucket_parents": dict(bucket_parents),
        "bucket_children": dict(bucket_children),
        "add_errors": len(errors),
        "add_calls": call_count,
        "add_error_rate": round(len(errors) / call_count, 6) if call_count else 0,
        "error_types": dict(error_types),
        "sources_referenced_by_multiple_children": len(duplicated_sources),
        "max_children_per_source": max(source_child_counts.values(), default=0),
        "add_elapsed_seconds": round(float(timings.get("elapsed_ms", 0)) / 1000, 3),
    }


def _question_slices(job: str, metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if job not in JOBS:
        return {}
    dataset_path = Path(JOBS[job]["dataset"])
    conversations = adapter_for_path(dataset_path).load(
        dataset_path,
        max_conversations=int(JOBS[job]["conversation_index"]) + 1,
    )
    questions = conversations[int(JOBS[job]["conversation_index"])].questions
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for question, row in zip(questions, metrics):
        label = str(
            question.metadata.get("label")
            or question.metadata.get("category")
            or question.metadata.get("question_type")
            or "ALL"
        )
        grouped[label].append(row)
    return {label: _score_rows(rows) for label, rows in sorted(grouped.items())}


def _score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    return {
        "count": count,
        "accuracy": round(sum(float(row.get("llm_score", 0)) for row in rows) / count, 6),
        "f1": round(sum(float(row.get("f1_score", 0)) for row in rows) / count, 6),
    }


def _normalize_error(message: str) -> str:
    for marker in (
        "UPDATE operation parent id cannot be 'null'",
        "UPDATE bucket_key does not match existing parent",
        "UPDATE bucket_type does not match existing parent",
        "UPDATE parent id not found",
        "UPDATE child id not found",
        "missing source_ids/source_id",
        "operation source_id not found",
    ):
        if marker in message:
            return marker
    return message[:160] or "UNKNOWN"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
