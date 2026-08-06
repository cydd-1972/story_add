"""Evaluate Claude Opus with fixed, previously saved dense-retrieval evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_system.benchmark_runner import (
    ANSWER_PROMPT,
    ANSWER_PROMPT_NL,
    EVAL_PROMPT,
    BenchmarkResult,
    BucketBenchmarkRunner,
    _evaluation_metric,
    _format_answer_history,
    _score_summary,
    read_qa_rows,
)
from memory_system.env_config import V6Config, load_env
from memory_system.llm_client import OpenAICompatibleChatClient, parse_json_object


OUTPUT_ROOT = ROOT / "outputs" / "opus_answer_cached_search"
JOBS = ("locomo_conv1", "locomo_conv2", "halumem_user0", "halumem_user1", "story_trace1", "story_trace3", "story_trace5", "story_trace6")
OPUS_FREEDOM_GROUPS = {
    "halumem_user1": "group1",
    "locomo_conv2": "group3",
    "story_trace1": "group2",
    "story_trace3": "group3",
    "story_trace5": "group1",
    "story_trace6": "group2",
}


def _source(scheme: str, job: str) -> Path:
    if scheme == "4omini_capability_6bucket":
        root = (
            ROOT / "outputs/write_refinement_dense/round0_capability_story/capability_6bucket"
            if job.startswith("story_")
            else ROOT / "outputs/write_ablation_dense/capability_6bucket"
        )
        model = "gpt-4o-mini"
    elif scheme == "4omini_round2":
        root = ROOT / "outputs/write_refinement_dense/round2_flat_coverage_chain/refine_v2_coverage_chain"
        model = "gpt-4o-mini"
    elif scheme == "opus_freedom_aux":
        root = ROOT / "outputs/minimal_freeform_claude_opus_extended" / OPUS_FREEDOM_GROUPS[job] / "minimal_freeform"
        model = "claude-opus-4-7"
    elif scheme == "4omini_freedom_aux":
        root = ROOT / "outputs/minimal_freeform_gpt4omini_extended" / OPUS_FREEDOM_GROUPS[job] / "minimal_freeform"
        model = "gpt-4o-mini"
    elif scheme == "opus_capability_6bucket":
        root = ROOT / "outputs/opus_writer_2x2/final_capability/capability_6bucket"
        model = "claude-opus-4-7"
    elif scheme == "opus_round2":
        root = ROOT / "outputs/opus_writer_2x2/final_round2/refine_v2_coverage_chain"
        model = "claude-opus-4-7"
    else:
        raise ValueError(scheme)
    return root / job / "memory_only" / model / job / "search_results_answerhistory.json"


def _task_list(include_aux: bool) -> list[dict[str, str]]:
    tasks = [
        {"scheme": scheme, "job": job, "source": str(_source(scheme, job))}
        for scheme in ("4omini_capability_6bucket", "4omini_round2", "opus_capability_6bucket", "opus_round2")
        for job in JOBS
    ]
    if include_aux:
        tasks.extend(
            {"scheme": "opus_freedom_aux", "job": job, "source": str(_source("opus_freedom_aux", job))}
            for job in OPUS_FREEDOM_GROUPS
        )
    return tasks


def _complete(client: OpenAICompatibleChatClient, prompt: str, max_tokens: int) -> tuple[str, float, str | None]:
    try:
        result = client.complete(prompt, max_tokens=max_tokens)
        return result.text.strip() or "Unknown", result.elapsed_ms, None
    except Exception as exc:  # Preserve a row for every source question.
        return "Unknown", 0.0, str(exc)


def _run_task(task: dict[str, str], config: V6Config, answer_concurrency: int, eval_concurrency: int) -> dict[str, Any]:
    source = Path(task["source"])
    if not source.exists():
        return {**task, "status": "missing_source"}
    rows = read_qa_rows(source)
    out_dir = OUTPUT_ROOT / task["scheme"] / task["job"] / "claude-opus-4-7" / "answer_from_cached_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    answer_client = OpenAICompatibleChatClient(config.add_api_key, config.add_api_base, "claude-opus-4-7", max_retries=10)
    eval_client = OpenAICompatibleChatClient(config.evaluator_api_key, config.evaluator_api_base, config.evaluator_model, max_retries=10)
    traces: list[dict[str, Any]] = []

    def answer_one(index: int, source_row: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any]]:
        row = dict(source_row)
        row.setdefault("question_id", f"{task['scheme']}:{task['job']}:{index}")
        is_nl = row.get("question") != row.get("question_raw")
        prompt = (ANSWER_PROMPT_NL if is_nl else ANSWER_PROMPT).format(
            memory_history=_format_answer_history(row.get("selected_memories", [])), question=row["question"]
        )
        answer, elapsed_ms, error = _complete(answer_client, prompt, 1024)
        row["predicted_answer"] = answer
        row["timings_ms"] = {**dict(row.get("timings_ms", {})), "answer_generation_ms": elapsed_ms}
        trace = {"stage": "answer", "model": "claude-opus-4-7", "question": row["question"], "response": answer, "error": error, "elapsed_ms": elapsed_ms}
        return index, row, trace

    answered: list[dict[str, Any] | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max(1, answer_concurrency)) as executor:
        futures = [executor.submit(answer_one, index, row) for index, row in enumerate(rows)]
        for future in as_completed(futures):
            index, row, trace = future.result()
            answered[index] = row
            traces.append(trace)

    def eval_one(index: int, answer_row: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any]]:
        prompt = EVAL_PROMPT.format(question=answer_row["question"], gold_answer="; ".join(answer_row["gold_answer"]), generated_answer=answer_row["predicted_answer"])
        response, elapsed_ms, error = _complete(eval_client, prompt, 512)
        label = "WRONG"
        if not error:
            try:
                label = str(parse_json_object(response).get("label", "WRONG")).upper()
            except Exception as exc:
                error = f"invalid evaluator response: {exc}"
        row = dict(answer_row)
        row["llm_score"] = 1 if label == "CORRECT" else 0
        row["timings_ms"] = {**dict(row.get("timings_ms", {})), "eval_ms": elapsed_ms}
        trace = {"stage": "eval", "model": config.evaluator_model, "question": row["question"], "response": response, "error": error, "elapsed_ms": elapsed_ms}
        return index, row, trace

    final_rows: list[dict[str, Any] | None] = [None] * len(answered)
    with ThreadPoolExecutor(max_workers=max(1, eval_concurrency)) as executor:
        futures = [executor.submit(eval_one, index, row) for index, row in enumerate(answered) if row is not None]
        for future in as_completed(futures):
            index, row, trace = future.result()
            final_rows[index] = row
            traces.append(trace)
    clean_rows = [row for row in final_rows if row is not None]
    answer_errors = sum(1 for trace in traces if trace["stage"] == "answer" and trace["error"])
    eval_errors = sum(1 for trace in traces if trace["stage"] == "eval" and trace["error"])
    metadata = {
        "source_search_results": str(source),
        "writer_scheme": task["scheme"],
        "writer_model": "claude-opus-4-7" if task["scheme"] in {"opus_freedom_aux", "opus_capability_6bucket", "opus_round2"} else "gpt-4o-mini",
        "answer_model": "claude-opus-4-7",
        "evaluator_model": config.evaluator_model,
        "retrieval_reused": True,
        "retrieval_mode": "dense memory_only (reused prior selected evidence)",
        "question_count": len(clean_rows),
        "answer_errors": answer_errors,
        "eval_errors": eval_errors,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    result = BenchmarkResult(
        search_results=clean_rows,
        evaluation_metrics=[_evaluation_metric(row) for row in clean_rows],
        llm_trace=traces,
        timings={**metadata, "started_at": started, "finished_at": time.time()},
    )
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - started) * 1000
    BucketBenchmarkRunner(config=config, output_dir=OUTPUT_ROOT)._flush_outputs(out_dir, result)
    (out_dir / "score_summary_answerhistory.json").write_text(json.dumps(_score_summary(clean_rows), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**task, "status": "completed", "run_dir": str(out_dir), **metadata}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default=".env")
    parser.add_argument("--task-workers", type=int, default=2)
    parser.add_argument("--answer-concurrency", type=int, default=2)
    parser.add_argument("--eval-concurrency", type=int, default=4)
    parser.add_argument("--include-opus-freedom-aux", action="store_true")
    parser.add_argument("--include-4omini-freedom-aux", action="store_true")
    parser.add_argument("--schemes", help="comma-separated subset of schemes to run")
    parser.add_argument("--jobs", help="comma-separated subset of jobs to run")
    args = parser.parse_args()
    load_env(ROOT / args.env)
    config = V6Config.from_env(ROOT / args.env)
    tasks = _task_list(args.include_opus_freedom_aux)
    if args.include_4omini_freedom_aux:
        tasks.extend(
            {"scheme": "4omini_freedom_aux", "job": job, "source": str(_source("4omini_freedom_aux", job))}
            for job in OPUS_FREEDOM_GROUPS
        )
    if args.schemes:
        requested = {item.strip() for item in args.schemes.split(",") if item.strip()}
        tasks = [task for task in tasks if task["scheme"] in requested]
    if args.jobs:
        requested_jobs = {item.strip() for item in args.jobs.split(",") if item.strip()}
        tasks = [task for task in tasks if task["job"] in requested_jobs]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps({"tasks": tasks, "started_at": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8")
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.task_workers)) as executor:
        futures = [executor.submit(_run_task, task, config, args.answer_concurrency, args.eval_concurrency) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            (OUTPUT_ROOT / "launch_state.json").write_text(json.dumps({"updated_at": time.time(), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"completed": len(results), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
