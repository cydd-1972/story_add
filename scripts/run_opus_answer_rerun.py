"""Rerun downstream QA from fixed write snapshots with Claude Opus as Answer only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from memory_system.env_config import load_env


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "opus_answer_rerun"
JOBS = {
    "locomo_conv1": ("test_data/locomo_refined.json", 0, False),
    "locomo_conv2": ("test_data/locomo_refined.json", 1, False),
    "halumem_user0": ("test_data/HaluMem-Medium.jsonl", 0, False),
    "halumem_user1": ("test_data/HaluMem-Medium.jsonl", 1, False),
    "story_trace1": ("trace_qa_new/trace1_final.json", 0, True),
    "story_trace3": ("trace_qa_new/trace3_final.json", 0, True),
    "story_trace5": ("trace_qa_new/trace5_final.json", 0, True),
    "story_trace6": ("trace_qa_new/trace6_final.json", 0, True),
}


def _snapshot(scheme: str, job: str) -> Path:
    if scheme == "4omini_capability_6bucket":
        if job.startswith("story_"):
            base = ROOT / "outputs/write_refinement_dense/round0_capability_story/capability_6bucket"
        else:
            base = ROOT / "outputs/write_ablation_dense/capability_6bucket"
    elif scheme in {"4omini_round2", "raw_session"}:
        base = ROOT / "outputs/write_refinement_dense/round2_flat_coverage_chain/refine_v2_coverage_chain"
    elif scheme == "opus_freedom_aux":
        groups = {
            "halumem_user1": "group1",
            "locomo_conv2": "group3",
            "story_trace1": "group2",
            "story_trace3": "group3",
            "story_trace5": "group1",
            "story_trace6": "group2",
        }
        base = ROOT / "outputs/minimal_freeform_claude_opus_extended" / groups[job] / "minimal_freeform"
        return base / job / "_shared_bucket_add" / "claude-opus-4-7" / job
    else:
        raise ValueError(f"unknown scheme {scheme}")
    return base / job / "_shared_bucket_add" / "gpt-4o-mini" / job


def _tasks(include_aux: bool) -> list[dict[str, Any]]:
    schemes = ["4omini_capability_6bucket", "4omini_round2", "raw_session"]
    tasks = [{"scheme": scheme, "job": job} for scheme in schemes for job in JOBS]
    if include_aux:
        tasks.extend(
            {"scheme": "opus_freedom_aux", "job": job}
            for job in ("halumem_user1", "locomo_conv2", "story_trace1", "story_trace3", "story_trace5", "story_trace6")
        )
    for task in tasks:
        task["snapshot"] = _snapshot(task["scheme"], task["job"])
    return tasks


def _run_task(task: dict[str, Any], args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    job = task["job"]
    dataset, index, strip_mcq = JOBS[job]
    snapshot = task["snapshot"]
    if not (snapshot / "add_snapshot.json").exists():
        return {**task, "status": "missing_snapshot"}

    out_dir = OUTPUT_ROOT / task["scheme"] / job
    log_path = OUTPUT_ROOT / "logs" / f"{task['scheme']}__{job}.log"
    task_env = dict(env)
    if task["scheme"] == "raw_session":
        task_env.update(
            V6_SEARCH_TOP_K="0",
            V6_SEARCH_SOURCE_TOP_K="30",
            V6_SEARCH_SOURCE_UNIT="raw_session",
            V6_ANSWER_INCLUDE_MEMORY="0",
        )
    else:
        task_env.update(
            V6_SEARCH_TOP_K="30",
            V6_SEARCH_SOURCE_TOP_K="0",
            V6_SEARCH_SOURCE_UNIT="utterance",
            V6_ANSWER_INCLUDE_MEMORY="1",
        )
    task_env["V6_ANSWER_STRIP_MCQ"] = "1" if strip_mcq else "0"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.rerun_qa_from_snapshot",
        "--snapshot-run-dir", str(snapshot.relative_to(ROOT)),
        "--data-root", ".",
        "--dataset", dataset,
        "--conversation-index", str(index),
        "--output-dir", str(out_dir.relative_to(ROOT)),
        "--env", args.env,
        "--add-model", "claude-opus-4-7" if task["scheme"] == "opus_freedom_aux" else "gpt-4o-mini",
        "--run-name", "opus_answer",
    ]
    if args.max_questions:
        cmd += ["--max-questions", str(args.max_questions)]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(cmd, cwd=ROOT, env=task_env, stdout=log, stderr=subprocess.STDOUT, check=False)
    return {
        **task,
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "elapsed_seconds": round(time.time() - started, 1),
        "run_dir": str(out_dir / ("claude-opus-4-7" if task["scheme"] == "opus_freedom_aux" else "gpt-4o-mini") / "opus_answer"),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default=".env")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--include-opus-freedom-aux", action="store_true")
    parser.add_argument("--schemes", help="comma-separated subset of schemes to run")
    args = parser.parse_args()
    load_env(ROOT / args.env)
    if not os.getenv("ADD_API_KEY") or not os.getenv("ADD_API_BASE"):
        raise RuntimeError("ADD_API_KEY and ADD_API_BASE are required for Opus Answer")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "logs").mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(
        ANSWER_API_KEY=os.environ["ADD_API_KEY"],
        ANSWER_API_BASE=os.environ["ADD_API_BASE"],
        ANSWER_MODEL="claude-opus-4-7",
        V6_RETRIEVAL="dense",
        V6_SEARCH_CONCURRENCY="4",
        V6_ANSWER_CONCURRENCY="2",
        V6_EVAL_CONCURRENCY="4",
        V6_DOWNSTREAM_CONCURRENCY="4",
        V6_EMBEDDING_BATCH_SIZE="4",
    )
    tasks = _tasks(args.include_opus_freedom_aux)
    if args.schemes:
        requested = {item.strip() for item in args.schemes.split(",") if item.strip()}
        tasks = [task for task in tasks if task["scheme"] in requested]
    if args.smoke:
        tasks = [
            task
            for task in tasks
            if task["scheme"] == "4omini_round2" and task["job"] == "story_trace1"
        ]
        args.max_questions = args.max_questions or 1
    manifest = {
        "answer_model": "claude-opus-4-7",
        "retrieval": "dense",
        "created_at": time.time(),
        "tasks": [{"scheme": t["scheme"], "job": t["job"], "snapshot": str(t["snapshot"])} for t in tasks],
    }
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(_run_task, task, args, env) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            (OUTPUT_ROOT / "launch_state.json").write_text(
                json.dumps({"updated_at": time.time(), "results": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    print(json.dumps({"tasks": len(tasks), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
