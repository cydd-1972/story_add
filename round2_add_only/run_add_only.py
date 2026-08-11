#!/usr/bin/env python3
"""Portable Round2 writer-only runner for the frozen 2+2+4 data bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from memory_system.llm_client import ChatResult, OpenAICompatibleChatClient
from memory_system.models import SourceMessage
from memory_system.prompts import PromptBuilder
from memory_system.semantic import OpenAICompatibleEmbeddingClient, SemanticMemoryRetriever
from memory_system.source_adapters import AdaptedConversation, AdaptedMessage, AdaptedUnit
from memory_system.store import MemoryStore
from memory_system.time_utils import anchor_time_from_unit, resolved_time_from_text
from memory_system.writers import CoordinatedBucketWriter

BUCKET_TYPES = ("profile", "timeline", "preference", "relationship", "evidence", "list")
DEFAULT_JOBS = (
    "locomo_conv1", "locomo_conv2", "halumem_user0", "halumem_user1",
    "story_trace1", "story_trace3", "story_trace5", "story_trace6",
)


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return cleaned.strip("._") or "run"


def finish_reason(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    return str(choices[0].get("finish_reason") or "")


class ConfigurableChatClient(OpenAICompatibleChatClient):
    def __init__(self, *args: Any, enable_thinking: bool | None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.enable_thinking = enable_thinking

    def complete(self, prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking
        return self._post(payload)


class TracedModelClient:
    """Adapter used by CoordinatedBucketWriter; saves one trace per API attempt."""

    def __init__(self, client: ConfigurableChatClient, trace_dir: Path, unit_index: int,
                 unit_id: str, max_tokens: int) -> None:
        self.client = client
        self.trace_dir = trace_dir
        self.unit_index = unit_index
        self.unit_id = unit_id
        self.max_tokens = max_tokens
        self.call_index = 0

    def complete(self, prompt: str) -> str | None:
        self.call_index += 1
        started = time.time()
        trace: dict[str, Any] = {
            "stage": "add", "model": self.client.model, "unit_index": self.unit_index,
            "unit_id": self.unit_id, "call_index": self.call_index,
            "requested_max_tokens": self.max_tokens, "prompt": prompt, "started_at": started,
        }
        try:
            result = self.client.complete(prompt, temperature=0.0, max_tokens=self.max_tokens)
            reason = finish_reason(result.raw)
            trace.update({
                "output": result.text, "elapsed_ms": result.elapsed_ms,
                "finish_reason": reason, "usage": result.raw.get("usage", {}), "error": None,
            })
            self._save(trace)
            if reason == "length":
                raise RuntimeError(
                    f"writer output hit max_tokens={self.max_tokens}; refusing truncated JSON"
                )
            return result.text
        except Exception as exc:
            if "output" not in trace:
                trace.update({
                    "output": "", "elapsed_ms": (time.time() - started) * 1000,
                    "finish_reason": "", "usage": {}, "error": str(exc),
                })
                self._save(trace)
            raise

    def _save(self, value: dict[str, Any]) -> None:
        name = f"{self.unit_index:04d}_{safe_name(self.unit_id)}_call{self.call_index:02d}.json"
        atomic_json(self.trace_dir / name, value)


def load_conversation(path: Path) -> tuple[AdaptedConversation, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    units = []
    for raw_unit in payload.get("units", []):
        messages = [
            AdaptedMessage(
                source_id=str(item["source_id"]), speaker=str(item.get("speaker", "")),
                text=str(item.get("text", "")), metadata=dict(item.get("metadata") or {}),
            )
            for item in raw_unit.get("messages", [])
        ]
        units.append(AdaptedUnit(
            unit_id=str(raw_unit["unit_id"]), unit_type=str(raw_unit.get("unit_type", "session")),
            messages=messages, metadata=dict(raw_unit.get("metadata") or {}),
        ))
    return AdaptedConversation(
        conversation_id=str(payload["conversation_id"]), dataset_name=str(payload["dataset_name"]),
        speaker_a=str(payload.get("speaker_a", "user")),
        speaker_b=str(payload.get("speaker_b", "assistant")), units=units, questions=[],
        metadata={"job_id": payload["job_id"], "dataset": payload["dataset"]},
    ), payload


def source_messages(unit: AdaptedUnit) -> list[SourceMessage]:
    digits = "".join(char for char in unit.unit_id if char.isdigit())
    turn = int(digits) if digits else 0
    return [
        SourceMessage(
            id=message.source_id, turn=turn, role=message.speaker,  # type: ignore[arg-type]
            text=message.text, session_id=unit.unit_id,
        )
        for message in unit.messages
    ]


def attach_time_fields(operation: Any, unit: AdaptedUnit) -> None:
    anchor_time = anchor_time_from_unit(unit)
    for child in operation.data.content:
        if anchor_time != "UNKNOWN":
            child.anchor_time = anchor_time
        child.resolved_time = resolved_time_from_text(child.text, child.anchor_time)


def checkpoint_value(*, job_id: str, model: str, next_unit_index: int, unit_count: int,
                     store: MemoryStore, status: str, started_at: float) -> dict[str, Any]:
    return {
        "format_version": "round2_add_only_checkpoint_v1", "job_id": job_id,
        "model": model, "status": status, "next_unit_index": next_unit_index,
        "unit_count": unit_count, "memory_parent_count": len(store.memories),
        "memory_child_count": sum(len(item.data.content) for item in store.memories),
        "started_at": started_at, "updated_at": time.time(), "store": store.to_dict(),
    }


def summarize_run(run_dir: Path, job_id: str, model: str, unit_count: int,
                  store: MemoryStore, status: str, started_at: float) -> dict[str, Any]:
    error_count = 0
    for path in (run_dir / "sessions").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        error_count += len(row.get("errors", []))
    return {
        "job_id": job_id, "model": model, "status": status, "unit_count": unit_count,
        "memory_parent_count": len(store.memories),
        "memory_child_count": sum(len(item.data.content) for item in store.memories),
        "recorded_error_count": error_count, "elapsed_seconds": time.time() - started_at,
        "run_dir": str(run_dir),
    }


def run_conversation(*, input_path: Path, output_root: Path, model: str,
                     chat_client: ConfigurableChatClient,
                     embedding_client: OpenAICompatibleEmbeddingClient,
                     max_tokens: int, max_units: int | None, threshold: float,
                     writer_top_k: int, history_window: int) -> dict[str, Any]:
    conversation, source_payload = load_conversation(input_path)
    job_id = str(source_payload["job_id"])
    run_dir = output_root / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.json"
    target_count = min(len(conversation.units), max_units) if max_units else len(conversation.units)
    started_at = time.time()
    next_index = 0
    store = MemoryStore()
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if str(checkpoint.get("model")) != model:
            raise RuntimeError(
                f"{job_id}: checkpoint model={checkpoint.get('model')!r} differs from --model={model!r}"
            )
        next_index = int(checkpoint.get("next_unit_index", 0))
        started_at = float(checkpoint.get("started_at", started_at))
        store = MemoryStore.from_dict(checkpoint.get("store") or {})
        if checkpoint.get("status") == "completed" and next_index >= target_count:
            return summarize_run(run_dir, job_id, model, target_count, store, "reused", started_at)

    prompt_group = "story" if source_payload["prompt_variant"] == "round2_story" else "general"
    prompt_dir = ROOT / "prompts" / prompt_group
    session_dir = run_dir / "sessions"
    trace_dir = run_dir / "traces"
    session_dir.mkdir(exist_ok=True)
    trace_dir.mkdir(exist_ok=True)
    atomic_json(run_dir / "run_manifest.json", {
        "format_version": "round2_add_only_run_v1", "job_id": job_id,
        "dataset": source_payload["dataset"], "conversation_id": conversation.conversation_id,
        "input_file": str(input_path.relative_to(ROOT)), "input_sha256": sha256(input_path),
        "prompt_file": str((prompt_dir / "coordinated_bucket_prompt.txt").relative_to(ROOT)),
        "prompt_sha256": sha256(prompt_dir / "coordinated_bucket_prompt.txt"), "model": model,
        "settings": {
            "temperature": 0.0, "max_tokens": max_tokens,
            "history_window_units": history_window, "retrieval": "dense_cosine_parent",
            "retrieval_threshold": threshold, "retrieval_top_k_per_bucket": writer_top_k,
            "bucket_types": list(BUCKET_TYPES), "writer_calls_per_unit": 1, "qa_stage": False,
        },
    })

    for unit_index in range(next_index, target_count):
        unit = conversation.units[unit_index]
        unit_started = time.perf_counter()
        store.add_sources(source_messages(unit))
        retriever = SemanticMemoryRetriever(
            store, embedding_client, threshold=threshold, top_k=writer_top_k,
            bucket_types=BUCKET_TYPES,
        )
        retrieved = retriever.retrieve_existing(unit.query_text)
        retrieved_by_bucket = {
            bucket: [{"score": item.score, "memory": item.memory.to_dict()}
                     for item in retrieved.get(bucket, [])]
            for bucket in BUCKET_TYPES
        }
        traced_model = TracedModelClient(
            chat_client, trace_dir, unit_index, unit.unit_id, max_tokens
        )
        unit_writer = CoordinatedBucketWriter(PromptBuilder(prompt_dir), traced_model)
        operations, normalization_errors = unit_writer.write_buckets(
            bucket_types=BUCKET_TYPES, retrieved_memory=retrieved_by_bucket,
            history_turns=conversation.units[max(0, unit_index - history_window):unit_index],
            current_turn=unit, speaker_a=conversation.speaker_a, speaker_b=conversation.speaker_b,
        )
        errors: list[dict[str, Any]] = [
            {"stage": "normalize", "error": value} for value in normalization_errors
        ]
        applied = 0
        for operation in operations:
            attach_time_fields(operation, unit)
            try:
                if store.apply_operation(operation) is not None:
                    applied += 1
            except Exception as exc:
                errors.append({
                    "stage": "apply", "bucket_type": operation.data.bucket_type,
                    "bucket_key": operation.data.bucket_key, "error": str(exc),
                })
        atomic_json(session_dir / f"{unit_index:04d}_{safe_name(unit.unit_id)}.json", {
            "job_id": job_id, "model": model, "unit_index": unit_index,
            "unit_id": unit.unit_id, "unit_type": unit.unit_type,
            "current_source_ids": [item.source_id for item in unit.messages],
            "retrieved_memory_counts": {
                bucket: len(retrieved_by_bucket[bucket]) for bucket in BUCKET_TYPES
            },
            "retrieved_memory_by_bucket": retrieved_by_bucket,
            "normalized_operations": [operation.to_dict() for operation in operations],
            "applied_operations": applied, "errors": errors,
            "memory_parent_count": len(store.memories),
            "memory_child_count": sum(len(item.data.content) for item in store.memories),
            "elapsed_ms": (time.perf_counter() - unit_started) * 1000,
        })
        atomic_json(checkpoint_path, checkpoint_value(
            job_id=job_id, model=model, next_unit_index=unit_index + 1,
            unit_count=target_count, store=store, status="running", started_at=started_at,
        ))
        print(json.dumps({
            "event": "unit_done", "job": job_id, "unit": f"{unit_index + 1}/{target_count}",
            "parents": len(store.memories),
            "children": sum(len(item.data.content) for item in store.memories),
            "errors": len(errors),
        }, ensure_ascii=False), flush=True)

    atomic_json(run_dir / "final_store.json", store.to_dict())
    atomic_json(checkpoint_path, checkpoint_value(
        job_id=job_id, model=model, next_unit_index=target_count,
        unit_count=target_count, store=store, status="completed", started_at=started_at,
    ))
    summary = summarize_run(run_dir, job_id, model, target_count, store, "completed", started_at)
    atomic_json(run_dir / "summary.json", summary)
    return summary


def parse_optional_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in {"auto", "unset", "none"}:
        return None
    if lowered in {"0", "false", "no", "off"}:
        return False
    if lowered in {"1", "true", "yes", "on"}:
        return True
    raise argparse.ArgumentTypeError("expected auto, true, or false")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen Round2 writer stage only; no search/answer/eval stage."
    )
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--jobs", default="all", help="Comma-separated job IDs or all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-units", type=int, default=None, help="Smoke-test limit per job")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--request-retries", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--writer-top-k", type=int, default=5)
    parser.add_argument("--history-window", type=int, default=2)
    parser.add_argument(
        "--enable-thinking", type=parse_optional_bool, default=None,
        help="auto (omit field), true, or false; use false for Qwen non-thinking runs",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_env(args.env)
    add_key = os.getenv("ADD_API_KEY", "")
    add_base = os.getenv("ADD_API_BASE", "")
    embedding_key = os.getenv("EMBEDDING_API_KEY", "")
    embedding_base = os.getenv("EMBEDDING_API_BASE", "")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
    if not args.dry_run and not all((add_key, add_base, embedding_key, embedding_base)):
        raise SystemExit(
            "Missing ADD_API_KEY, ADD_API_BASE, EMBEDDING_API_KEY, or EMBEDDING_API_BASE"
        )

    jobs = list(DEFAULT_JOBS) if args.jobs == "all" else [
        item.strip() for item in args.jobs.split(",") if item.strip()
    ]
    unknown = sorted(set(jobs) - set(DEFAULT_JOBS))
    if unknown:
        raise SystemExit(f"unknown jobs: {unknown}")
    output_root = ROOT / "outputs" / safe_name(args.run_name)
    print(json.dumps({
        "event": "plan", "model": args.model, "run_name": args.run_name,
        "jobs": jobs, "workers": max(1, args.workers), "max_units": args.max_units,
        "max_tokens": args.max_tokens, "enable_thinking": args.enable_thinking,
        "output_root": str(output_root),
    }, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return

    chat_client = ConfigurableChatClient(
        add_key, add_base, args.model, timeout_s=args.timeout,
        max_retries=max(0, args.request_retries), enable_thinking=args.enable_thinking,
    )
    embedding_client = OpenAICompatibleEmbeddingClient(
        embedding_key, embedding_base, embedding_model,
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "0")),
        max_input_chars=int(os.getenv("EMBEDDING_MAX_INPUT_CHARS", "4000")),
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "4")), timeout_s=args.timeout,
        max_retries=max(0, args.request_retries),
    )

    output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as executor:
        futures = {
            executor.submit(
                run_conversation,
                input_path=ROOT / "data" / "conversations" / f"{job}.json",
                output_root=output_root, model=args.model, chat_client=chat_client,
                embedding_client=embedding_client, max_tokens=args.max_tokens,
                max_units=args.max_units, threshold=args.threshold,
                writer_top_k=args.writer_top_k, history_window=args.history_window,
            ): job
            for job in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                row = future.result()
                summaries.append(row)
                print(json.dumps({"event": "job_done", **row}, ensure_ascii=False), flush=True)
            except Exception as exc:
                failure = {"job_id": job, "status": "failed", "error": str(exc)}
                failures.append(failure)
                print(json.dumps({"event": "job_failed", **failure}, ensure_ascii=False), flush=True)
            atomic_json(output_root / "summary.json", {
                "format_version": "round2_add_only_summary_v1", "model": args.model,
                "run_name": args.run_name, "planned_jobs": jobs,
                "completed": sorted(summaries, key=lambda item: item["job_id"]),
                "failed": sorted(failures, key=lambda item: item["job_id"]),
                "updated_at": time.time(),
            })
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
