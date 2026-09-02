from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.benchmark_runner import (
    BucketBenchmarkRunner,
    is_completed_run,
    reset_run_artifacts,
)
from memory_system.env_config import V6Config, load_env
from memory_system.source_adapters import AdaptedConversation, adapter_for_path
from memory_system.store import MemoryStore
from scripts.run_write_ablation import (
    CAPABILITY_BUCKETS,
    LoadedJob,
    _apply_mode_env,
    _final_store_row,
    _make_clients,
    _new_result,
    generate_prompt_variants,
)


DATASETS = {
    "locomo": {
        "path": PROJECT_ROOT / "test_data" / "locomo_refined.json",
        "job_prefix": "locomo_conv",
    },
    "halumem": {
        "path": PROJECT_ROOT / "test_data" / "HaluMem-Medium.jsonl",
        "job_prefix": "halumem_user",
    },
}
MODELS = {
    "gpt4o_mini_round2": "gpt-4o-mini",
    "opus_round2": "claude-opus-4-7",
}
SCHEME = "refine_v2_coverage_chain"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _load_jobs(dataset_names: list[str], start_index: int) -> list[tuple[str, LoadedJob]]:
    jobs: list[tuple[str, LoadedJob]] = []
    for dataset_name in dataset_names:
        spec = DATASETS[dataset_name]
        path = Path(spec["path"])
        conversations = adapter_for_path(path).load(path)
        for index, conversation in enumerate(conversations):
            if index < start_index:
                continue
            display_index = index + 1 if dataset_name == "locomo" else index
            job = LoadedJob(
                name=f"{spec['job_prefix']}{display_index}",
                conversation=conversation,
                conversation_index=index,
                dataset_path=path,
                strip_mcq=False,
            )
            jobs.append((dataset_name, job))
    return jobs


def _run_dir(
    output_root: Path,
    writer_id: str,
    dataset_name: str,
    model: str,
    job_name: str,
    config: V6Config,
    prompt_dir: Path,
) -> Path:
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / writer_id / dataset_name,
        search_mode="vector",
    )
    return runner._run_dir(model, job_name)


def _completed_summary(
    *,
    run_dir: Path,
    writer_id: str,
    model: str,
    dataset_name: str,
    job: LoadedJob,
    status: str,
) -> dict[str, Any]:
    checkpoint_path = run_dir / "checkpoint.json"
    checkpoint = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {}
    )
    timings = checkpoint.get("timings", {})
    return {
        "writer_id": writer_id,
        "model": model,
        "dataset": dataset_name,
        "job": job.name,
        "conversation_index": job.conversation_index,
        "conversation_id": job.conversation.conversation_id,
        "sessions": len(job.conversation.units),
        "status": status,
        "add_error_count": timings.get("add_error_count", 0),
        "memory_parents": timings.get("memory_parents"),
        "memory_children": timings.get("memory_children"),
        "elapsed_seconds": timings.get("elapsed_ms", 0) / 1000,
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
    }


def _run_one(
    *,
    output_root: Path,
    writer_id: str,
    model: str,
    dataset_name: str,
    job: LoadedJob,
    config: V6Config,
    prompt_dir: Path,
    reuse_completed: bool,
) -> dict[str, Any]:
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / writer_id / dataset_name,
        search_mode="vector",
    )
    run_dir = runner._run_dir(model, job.name)
    if reuse_completed and is_completed_run(run_dir) and (run_dir / "final_store.json").exists():
        return _completed_summary(
            run_dir=run_dir,
            writer_id=writer_id,
            model=model,
            dataset_name=dataset_name,
            job=job,
            status="reused",
        )
    if run_dir.exists():
        reset_run_artifacts(run_dir)

    clients = _make_clients(config, model)
    result = _new_result(
        job=job,
        scheme_name=SCHEME,
        add_model=model,
        mode="add_only",
        config=config,
        topk=30,
        max_units=None,
        max_questions=None,
        prompt_dir=prompt_dir,
        bucket_types=tuple(CAPABILITY_BUCKETS),
        extra={
            "writer_id": writer_id,
            "add_kind": "coordinated_shared",
            "preference_candidate_run": True,
        },
    )
    runner._flush_outputs(run_dir, result)
    store = MemoryStore()
    runner._run_add(
        job.conversation,
        store,
        clients["add"],
        clients["embedding"],
        result,
        run_dir,
        max_units=None,
    )
    result.add_snapshot.append(_final_store_row(job, model, "add_only", store))
    add_errors = sum(
        len(row.get("errors", []))
        for row in result.add_snapshot
        if row.get("unit_id")
    )
    result.timings.update(
        {
            "finished_at": time.time(),
            "stage": "completed",
            "add_error_count": add_errors,
            "memory_parents": len(store.memories),
            "memory_children": sum(len(memory.data.content) for memory in store.memories),
        }
    )
    result.timings["elapsed_ms"] = (
        result.timings["finished_at"] - result.timings["started_at"]
    ) * 1000
    runner._flush_outputs(run_dir, result)
    _write_json(run_dir / "final_store.json", store.to_dict())
    return _completed_summary(
        run_dir=run_dir,
        writer_id=writer_id,
        model=model,
        dataset_name=dataset_name,
        job=job,
        status="completed" if add_errors == 0 else "completed_with_errors",
    )


def _aggregate(
    planned: list[tuple[str, LoadedJob]],
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_sessions = sum(len(job.conversation.units) for _, job in planned)
    return {
        "scheme": SCHEME,
        "excluded_conversation_indices": [0, 1],
        "planned": {
            "conversations_per_writer": len(planned),
            "sessions_per_writer": expected_sessions,
            "writer_candidates": len(planned) * len(MODELS),
            "session_writes": expected_sessions * len(MODELS),
        },
        "completed": {
            "runs": len(summaries),
            "sessions": sum(row.get("sessions", 0) for row in summaries),
            "runs_with_errors": sum(
                row.get("status") == "completed_with_errors" for row in summaries
            ),
        },
        "runs": sorted(
            summaries,
            key=lambda row: (
                row.get("writer_id", ""),
                row.get("dataset", ""),
                row.get("conversation_index", -1),
            ),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate add-only GPT-4o-mini and Claude Opus Round 2 candidates for "
            "LoCoMo/HaluMem conversations after the first two."
        )
    )
    parser.add_argument("--env", default=".env")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/preference_round2_remaining"),
    )
    parser.add_argument("--datasets", default="locomo,halumem")
    parser.add_argument("--writers", default="gpt4o_mini_round2,opus_round2")
    parser.add_argument("--start-index", type=int, default=2)
    parser.add_argument("--gpt4o-concurrency", type=int, default=4)
    parser.add_argument("--opus-concurrency", type=int, default=2)
    parser.add_argument("--reuse-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_names = [item.strip() for item in args.datasets.split(",") if item.strip()]
    writer_ids = [item.strip() for item in args.writers.split(",") if item.strip()]
    unknown_datasets = sorted(set(dataset_names) - set(DATASETS))
    unknown_writers = sorted(set(writer_ids) - set(MODELS))
    if unknown_datasets or unknown_writers:
        raise SystemExit(
            f"unknown datasets={unknown_datasets}, writers={unknown_writers}"
        )

    output_root = args.output_root.resolve()
    jobs = _load_jobs(dataset_names, args.start_index)
    prompt_dir = generate_prompt_variants(
        PROJECT_ROOT / "prompts",
        output_root / "_prompt_variants",
        [SCHEME],
    )[SCHEME]
    plan = _aggregate(jobs, [])
    plan["writers"] = {writer_id: MODELS[writer_id] for writer_id in writer_ids}
    print(json.dumps({"event": "plan", **plan}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    load_env(args.env)
    os.environ["V6_BUCKET_TYPES"] = ",".join(CAPABILITY_BUCKETS)
    os.environ["V6_COORDINATED_ADD"] = "1"
    os.environ["V6_FREEFORM_ADD"] = "0"
    os.environ["V6_ADD_BUCKET_CONCURRENCY"] = "1"
    _apply_mode_env("memory_only", topk=30, strip_mcq=False)
    config = V6Config.from_env(args.env)

    limits = {
        "gpt4o_mini_round2": max(1, args.gpt4o_concurrency),
        "opus_round2": max(1, args.opus_concurrency),
    }
    executors = {
        writer_id: ThreadPoolExecutor(max_workers=limits[writer_id])
        for writer_id in writer_ids
    }
    futures: dict[Future[dict[str, Any]], tuple[str, str]] = {}
    summaries: list[dict[str, Any]] = []
    summary_path = output_root / "summary.json"
    try:
        for writer_id in writer_ids:
            for dataset_name, job in jobs:
                future = executors[writer_id].submit(
                    _run_one,
                    output_root=output_root,
                    writer_id=writer_id,
                    model=MODELS[writer_id],
                    dataset_name=dataset_name,
                    job=job,
                    config=config,
                    prompt_dir=prompt_dir,
                    reuse_completed=args.reuse_completed,
                )
                futures[future] = (writer_id, job.name)
        for future in as_completed(futures):
            writer_id, job_name = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "writer_id": writer_id,
                    "job": job_name,
                    "status": "failed",
                    "error": str(exc),
                }
            summaries.append(row)
            aggregate = _aggregate(jobs, summaries)
            _write_json(summary_path, aggregate)
            print(
                json.dumps(
                    {
                        "event": "run_done",
                        "completed_runs": len(summaries),
                        "total_runs": len(jobs) * len(writer_ids),
                        **row,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=False)

    aggregate = _aggregate(jobs, summaries)
    _write_json(summary_path, aggregate)
    print(json.dumps({"event": "all_done", **aggregate["completed"]}, ensure_ascii=False), flush=True)
    if any(row.get("status") in {"failed", "completed_with_errors"} for row in summaries):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
