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
from memory_system.llm_client import ChatResult, OpenAICompatibleChatClient


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_JOBS = (
    "locomo_conv1",
    "locomo_conv2",
    "halumem_user0",
    "halumem_user1",
    "story_trace1",
    "story_trace3",
    "story_trace5",
    "story_trace6",
)
STORY_DATASET = "trace_qa_new/refined/story_refined.json"
STORY_INDEX = {
    "story_trace1": 0,
    "story_trace3": 1,
    "story_trace5": 2,
    "story_trace6": 3,
}


class Qwen35ChatClient(OpenAICompatibleChatClient):
    """Pin Qwen Add calls to non-thinking mode and preserve finish telemetry."""

    def complete(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> ChatResult:
        if self.model != os.getenv("QWEN_WRITER_MODEL", DEFAULT_MODEL):
            return super().complete(prompt, temperature=temperature, max_tokens=max_tokens)

        primary_limit = int(os.getenv("QWEN_ADD_MAX_TOKENS", str(max(max_tokens, 8192))))
        retry_limit = max(primary_limit, int(os.getenv("QWEN_ADD_RETRY_MAX_TOKENS", "16384")))
        limits = [primary_limit] if retry_limit == primary_limit else [primary_limit, retry_limit]
        last: ChatResult | None = None
        for limit in limits:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": limit,
                "enable_thinking": False,
            }
            if os.getenv("QWEN_ADD_JSON_MODE") == "1":
                payload["response_format"] = {"type": "json_object"}
            repetition_penalty = float(os.getenv("QWEN_ADD_REPETITION_PENALTY", "1.0"))
            if repetition_penalty != 1.0:
                payload["repetition_penalty"] = repetition_penalty
            last = self._post(payload)
            self._record_telemetry(last, requested_max_tokens=limit)
            finish_reason = _finish_reason(last.raw)
            if finish_reason != "length":
                return last
        raise RuntimeError(
            f"Qwen Add output hit max_tokens twice ({primary_limit}, {retry_limit}); refusing truncated JSON"
        )

    def _record_telemetry(self, result: ChatResult, requested_max_tokens: int) -> None:
        path_text = os.getenv("QWEN_ADD_TELEMETRY")
        if not path_text:
            return
        path = Path(path_text)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": time.time(),
            "model": self.model,
            "requested_max_tokens": requested_max_tokens,
            "finish_reason": _finish_reason(result.raw),
            "usage": result.raw.get("usage", {}),
            "output_chars": len(result.text),
            "elapsed_ms": result.elapsed_ms,
            "json_mode": os.getenv("QWEN_ADD_JSON_MODE") == "1",
            "repetition_penalty": float(os.getenv("QWEN_ADD_REPETITION_PENALTY", "1.0")),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _finish_reason(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    return str(choices[0].get("finish_reason") or "")


def _configure_worker(
    job: str,
    env_path: str,
    telemetry: Path,
    model: str,
    add_max_tokens: int,
    add_retry_max_tokens: int,
) -> None:
    load_env(env_path)
    qwen_key = os.getenv("EVALUATOR_API_KEY", "")
    qwen_base = os.getenv("EVALUATOR_API_BASE", "")
    if not qwen_key or not qwen_base:
        raise RuntimeError("Qwen worker requires EVALUATOR_API_KEY and EVALUATOR_API_BASE")

    # Reuse the verified SiliconFlow credentials for Add only. Search, Answer,
    # embedding, and Eval continue using their existing configuration.
    os.environ["ADD_API_KEY"] = qwen_key
    os.environ["ADD_API_BASE"] = qwen_base
    os.environ["ADD_MODELS"] = model
    os.environ["QWEN_WRITER_MODEL"] = model
    os.environ["QWEN_ADD_TELEMETRY"] = str(telemetry)
    # Keep decoding identical across Qwen sizes for a fair writer comparison.
    os.environ.pop("QWEN_ADD_JSON_MODE", None)
    os.environ.pop("QWEN_ADD_REPETITION_PENALTY", None)
    os.environ["QWEN_ADD_MAX_TOKENS"] = str(add_max_tokens)
    os.environ["QWEN_ADD_RETRY_MAX_TOKENS"] = str(add_retry_max_tokens)

    import scripts.run_write_ablation as ablation
    from memory_system.source_adapters import LocomoAdapter

    ablation.OpenAICompatibleChatClient = Qwen35ChatClient
    default_adapter_for_path = ablation.adapter_for_path

    def adapter_for_qwen_job(path: str | Path):
        if Path(path).name == Path(STORY_DATASET).name:
            return LocomoAdapter()
        return default_adapter_for_path(path)

    ablation.adapter_for_path = adapter_for_qwen_job
    for story_job, index in STORY_INDEX.items():
        ablation.JOBS[story_job] = {
            "dataset": STORY_DATASET,
            "conversation_index": index,
            "strip_mcq": False,
        }


def _run_worker(args: argparse.Namespace) -> int:
    if len(args.jobs) != 1:
        raise SystemExit("--worker requires exactly one --jobs entry")
    job = args.jobs[0]
    worker_root = args.output_root / "_runs" / job
    telemetry = worker_root / "qwen_add_telemetry.jsonl"
    _configure_worker(
        job,
        args.env,
        telemetry,
        args.model,
        args.add_max_tokens,
        args.add_retry_max_tokens,
    )

    import scripts.run_write_ablation as ablation

    argv = [
        "run_write_ablation.py",
        "--env",
        args.env,
        "--output-root",
        str(worker_root),
        "--schemes",
        "refine_v2_coverage_chain",
        "--jobs",
        job,
        "--modes",
        "memory_only",
        "--add-model",
        args.model,
        "--add-bucket-concurrency",
        "1",
        "--downstream-concurrency",
        str(args.downstream_concurrency),
    ]
    if args.max_units is not None:
        argv.extend(["--max-units", str(args.max_units)])
    if args.max_questions is not None:
        argv.extend(["--max-questions", str(args.max_questions)])
    if args.force_restart:
        argv.append("--force-restart")
    old_argv = sys.argv
    try:
        sys.argv = argv
        ablation.main()
    finally:
        sys.argv = old_argv
    return 0


def _run_coordinator(args: argparse.Namespace) -> int:
    args.output_root.mkdir(parents=True, exist_ok=True)
    logs = args.output_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    commands: dict[str, list[str]] = {}
    for job in args.jobs:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "scripts.run_qwen35_round2_qa",
            "--worker",
            "--env",
            args.env,
            "--output-root",
            str(args.output_root),
            "--model",
            args.model,
            "--add-max-tokens",
            str(args.add_max_tokens),
            "--add-retry-max-tokens",
            str(args.add_retry_max_tokens),
            "--jobs",
            job,
            "--downstream-concurrency",
            str(args.downstream_concurrency),
        ]
        if args.max_units is not None:
            cmd.extend(["--max-units", str(args.max_units)])
        if args.max_questions is not None:
            cmd.extend(["--max-questions", str(args.max_questions)])
        if args.force_restart:
            cmd.append("--force-restart")
        commands[job] = cmd

    def run_one(job: str) -> dict[str, Any]:
        started = time.time()
        log_path = logs / f"{job}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                commands[job],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return {
            "job": job,
            "returncode": completed.returncode,
            "elapsed_seconds": round(time.time() - started, 2),
            "log": str(log_path),
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_jobs, len(args.jobs)))) as executor:
        futures = {executor.submit(run_one, job): job for job in args.jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({"event": "worker_done", **result}, ensure_ascii=False), flush=True)
            _write_coordinator_summary(
                args.output_root,
                args.jobs,
                results,
                args.model,
                args.add_max_tokens,
                args.add_retry_max_tokens,
            )
    _write_coordinator_summary(
        args.output_root,
        args.jobs,
        results,
        args.model,
        args.add_max_tokens,
        args.add_retry_max_tokens,
    )
    return 0 if all(item["returncode"] == 0 for item in results) else 1


def _write_coordinator_summary(
    output_root: Path,
    requested_jobs: list[str],
    workers: list[dict[str, Any]],
    model: str,
    add_max_tokens: int,
    add_retry_max_tokens: int,
) -> None:
    runs: list[dict[str, Any]] = []
    for job in requested_jobs:
        path = output_root / "_runs" / job / "summary.json"
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.extend(payload.get("runs", []))
    summary = {
        "model": model,
        "add_max_tokens": add_max_tokens,
        "add_retry_max_tokens": add_retry_max_tokens,
        "write_scheme": "refine_v2_coverage_chain",
        "mode": "memory_only",
        "answer_model": "gpt-4o-mini",
        "story_dataset": STORY_DATASET,
        "requested_jobs": requested_jobs,
        "workers": sorted(workers, key=lambda item: item["job"]),
        "runs": runs,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Round 2 QA with a pinned Qwen Writer and gpt-4o-mini Answer."
    )
    parser.add_argument("--env", default=".env")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--add-max-tokens", type=int, default=8192)
    parser.add_argument("--add-retry-max-tokens", type=int, default=16384)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/qwen35_writer_round2"))
    parser.add_argument("--jobs", default=",".join(DEFAULT_JOBS))
    parser.add_argument("--parallel-jobs", type=int, default=3)
    parser.add_argument("--downstream-concurrency", type=int, default=4)
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--force-restart", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.add_max_tokens <= 0 or args.add_retry_max_tokens < args.add_max_tokens:
        parser.error("token limits must satisfy 0 < add-max-tokens <= add-retry-max-tokens")
    args.jobs = [item.strip() for item in args.jobs.split(",") if item.strip()]
    unknown = sorted(set(args.jobs) - set(DEFAULT_JOBS))
    if unknown:
        parser.error(f"unknown jobs: {unknown}")
    return args


def main() -> None:
    args = parse_args()
    raise SystemExit(_run_worker(args) if args.worker else _run_coordinator(args))


if __name__ == "__main__":
    main()
