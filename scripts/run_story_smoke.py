from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.benchmark_runner import BenchmarkResult, BucketBenchmarkRunner
from memory_system.env_config import V6Config
from memory_system.llm_client import OpenAICompatibleChatClient
from memory_system.semantic import OpenAICompatibleEmbeddingClient
from memory_system.source_adapters import AdaptedConversation, adapter_for_path
from memory_system.store import MemoryStore

MODE_SPECS = {
    "raw_session": {
        "V6_SEARCH_TOP_K": "0",
        "V6_SEARCH_SOURCE_TOP_K": None,
        "V6_SEARCH_SOURCE_UNIT": "raw_session",
        "V6_ANSWER_INCLUDE_MEMORY": "0",
    },
    "memory_only": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": "0",
        "V6_SEARCH_SOURCE_UNIT": "utterance",
        "V6_ANSWER_INCLUDE_MEMORY": "1",
    },
    "mem_session": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": None,
        "V6_SEARCH_SOURCE_UNIT": "session",
        "V6_ANSWER_INCLUDE_MEMORY": "1",
    },
    "session_via_mem": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": None,
        "V6_SEARCH_SOURCE_UNIT": "session",
        "V6_ANSWER_INCLUDE_MEMORY": "0",
    },
}

BUCKET_QA_MODES = ("memory_only", "mem_session", "session_via_mem")
DEFAULT_DATASETS = (
    "test_data/story_qa/results/trace1_final.json",
    "test_data/story_qa/results/trace3_final.json",
    "test_data/story_qa/results/trace5_final.json",
    "test_data/story_qa/results/trace6_final.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Story QA runs across 4 retrieval modes. "
            "Per trace: one sources-only Add for raw_session, one bucket Add shared by the other three modes. "
            "Add stays sequential; search/answer/eval use V6_*_CONCURRENCY."
        )
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated story trace*_final.json paths",
    )
    parser.add_argument("--dataset", help="Single dataset path (overrides --datasets)")
    parser.add_argument("--output-root", default="outputs/story_full")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--add-model", default="claude-opus-4-7")
    parser.add_argument("--prompt-dir", default="prompts/story")
    parser.add_argument("--max-units", type=int, default=None, help="None/omit = all units; 0 also means all")
    parser.add_argument("--max-questions", type=int, default=None, help="None/omit = all questions; 0 also means all")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument(
        "--modes",
        default="raw_session,memory_only,mem_session,session_via_mem",
        help="Comma-separated mode names",
    )
    parser.add_argument(
        "--qa-mode-concurrency",
        type=int,
        default=3,
        help="Parallel QA modes after shared bucket Add (Add itself never concurrent)",
    )
    parser.add_argument(
        "--downstream-concurrency",
        type=int,
        default=None,
        help="Override V6_SEARCH/ANSWER/EVAL_CONCURRENCY for question-level parallelism",
    )
    args = parser.parse_args()

    if args.downstream_concurrency is not None:
        value = str(args.downstream_concurrency)
        for key in ("V6_SEARCH_CONCURRENCY", "V6_ANSWER_CONCURRENCY", "V6_EVAL_CONCURRENCY", "V6_DOWNSTREAM_CONCURRENCY"):
            os.environ[key] = value

    if args.dataset:
        dataset_paths = [_resolve_path(args.dataset)]
    else:
        dataset_paths = [_resolve_path(item.strip()) for item in args.datasets.split(",") if item.strip()]

    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    unknown = [mode for mode in modes if mode not in MODE_SPECS]
    if unknown:
        raise SystemExit(f"unknown modes: {unknown}; expected one of {list(MODE_SPECS)}")

    max_units = None if args.max_units in (None, 0) else args.max_units
    max_questions = None if args.max_questions in (None, 0) else args.max_questions

    all_summaries = []
    for dataset_path in dataset_paths:
        print(json.dumps({"event": "trace_start", "dataset": str(dataset_path)}, ensure_ascii=False), flush=True)
        summaries = _run_trace(
            dataset_path=dataset_path,
            output_root=Path(args.output_root),
            env_path=args.env,
            add_model=args.add_model,
            prompt_dir=args.prompt_dir,
            max_units=max_units,
            max_questions=max_questions,
            topk=args.topk,
            modes=modes,
            qa_mode_concurrency=max(1, args.qa_mode_concurrency),
        )
        all_summaries.extend(summaries)
        for summary in summaries:
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(json.dumps({"event": "trace_done", "dataset": str(dataset_path)}, ensure_ascii=False), flush=True)

    print(json.dumps({"runs": all_summaries}, ensure_ascii=False, indent=2), flush=True)


def _run_trace(
    *,
    dataset_path: Path,
    output_root: Path,
    env_path: str,
    add_model: str,
    prompt_dir: str,
    max_units: int | None,
    max_questions: int | None,
    topk: int,
    modes: list[str],
    qa_mode_concurrency: int,
) -> list[dict]:
    conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=1)
    if not conversations:
        raise RuntimeError(f"no conversations loaded from {dataset_path}")
    conversation = conversations[0]
    trace_name = _trace_name(dataset_path)
    summaries: list[dict] = []

    if "raw_session" in modes:
        summaries.append(
            _run_raw_session(
                conversation=conversation,
                dataset_path=dataset_path,
                output_root=output_root,
                env_path=env_path,
                add_model=add_model,
                prompt_dir=prompt_dir,
                max_units=max_units,
                max_questions=max_questions,
                topk=topk,
                trace_name=trace_name,
            )
        )

    bucket_modes = [mode for mode in modes if mode in BUCKET_QA_MODES]
    if not bucket_modes:
        return summaries

    # One sequential bucket Add shared by memory_only / mem_session / session_via_mem.
    shared_store, shared_add_snapshot, shared_add_dir = _run_shared_bucket_add(
        conversation=conversation,
        dataset_path=dataset_path,
        output_root=output_root,
        env_path=env_path,
        add_model=add_model,
        prompt_dir=prompt_dir,
        max_units=max_units,
        topk=topk,
        trace_name=trace_name,
    )

    # Build mode configs in the main thread first so parallel QA does not race on os.environ.
    mode_configs: dict[str, V6Config] = {}
    for mode in bucket_modes:
        _apply_mode_env(mode, topk=topk)
        mode_configs[mode] = V6Config.from_env(env_path)

    def _qa_job(mode: str) -> dict:
        return _run_bucket_qa_mode(
            mode=mode,
            config=mode_configs[mode],
            conversation=conversation,
            dataset_path=dataset_path,
            output_root=output_root,
            add_model=add_model,
            prompt_dir=prompt_dir,
            max_questions=max_questions,
            topk=topk,
            trace_name=trace_name,
            store=MemoryStore.from_dict(shared_store.to_dict()),
            add_snapshot=deepcopy(shared_add_snapshot),
            shared_add_dir=shared_add_dir,
        )

    if qa_mode_concurrency <= 1 or len(bucket_modes) == 1:
        for mode in bucket_modes:
            summaries.append(_qa_job(mode))
    else:
        with ThreadPoolExecutor(max_workers=min(qa_mode_concurrency, len(bucket_modes))) as executor:
            futures = {executor.submit(_qa_job, mode): mode for mode in bucket_modes}
            by_mode: dict[str, dict] = {}
            for future in as_completed(futures):
                mode = futures[future]
                by_mode[mode] = future.result()
            summaries.extend(by_mode[mode] for mode in bucket_modes)
    return summaries


def _run_raw_session(
    *,
    conversation: AdaptedConversation,
    dataset_path: Path,
    output_root: Path,
    env_path: str,
    add_model: str,
    prompt_dir: str,
    max_units: int | None,
    max_questions: int | None,
    topk: int,
    trace_name: str,
) -> dict:
    mode = "raw_session"
    _apply_mode_env(mode, topk=topk)
    config = V6Config.from_env(env_path)
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / mode,
        search_mode="vector",
    )
    result = _new_result(
        dataset_path=dataset_path,
        add_model=add_model,
        mode=mode,
        max_units=max_units,
        max_questions=max_questions,
        topk=topk,
        config=config,
        extra={"add_kind": "sources_only"},
    )
    run_dir = runner._run_dir(add_model, f"{conversation.dataset_name}_{trace_name}")
    runner._flush_outputs(run_dir, result)

    store = MemoryStore()
    # Sequential Add only (sources; no bucket LLM writes for raw_session).
    runner._run_add(conversation, store, clients["add"], clients["embedding"], result, run_dir, max_units=max_units)
    runner._run_qa(
        conversation,
        store,
        clients["search"],
        clients["answer"],
        clients["eval"],
        clients["embedding"],
        result,
        run_dir,
        max_questions=max_questions,
    )
    result.add_snapshot.append(_final_store_row(conversation, add_model, mode, store))
    _finalize(result, runner, run_dir)
    return _summary(mode, run_dir, result, max_units, add_reused=False)


def _run_shared_bucket_add(
    *,
    conversation: AdaptedConversation,
    dataset_path: Path,
    output_root: Path,
    env_path: str,
    add_model: str,
    prompt_dir: str,
    max_units: int | None,
    topk: int,
    trace_name: str,
) -> tuple[MemoryStore, list[dict], Path]:
    # Use mem_session env only to avoid raw_session skip; Add itself ignores retrieval flags.
    _apply_mode_env("mem_session", topk=topk)
    config = V6Config.from_env(env_path)
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / "_shared_bucket_add",
        search_mode="vector",
    )
    result = _new_result(
        dataset_path=dataset_path,
        add_model=add_model,
        mode="shared_bucket_add",
        max_units=max_units,
        max_questions=None,
        topk=topk,
        config=config,
        extra={"add_kind": "bucket_shared"},
    )
    run_dir = runner._run_dir(add_model, f"{conversation.dataset_name}_{trace_name}")
    runner._flush_outputs(run_dir, result)

    store = MemoryStore()
    # Sequential bucket Add — never concurrent across units/traces.
    runner._run_add(conversation, store, clients["add"], clients["embedding"], result, run_dir, max_units=max_units)
    result.add_snapshot.append(_final_store_row(conversation, add_model, "shared_bucket_add", store))
    result.timings["finished_at"] = time.time()
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
    runner._flush_outputs(run_dir, result)
    print(
        json.dumps(
            {
                "event": "shared_bucket_add_done",
                "trace": trace_name,
                "run_dir": str(run_dir),
                "memory_parents": len(store.memories),
                "sources": len(store.sources),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return store, list(result.add_snapshot), run_dir


def _run_bucket_qa_mode(
    *,
    mode: str,
    config: V6Config,
    conversation: AdaptedConversation,
    dataset_path: Path,
    output_root: Path,
    add_model: str,
    prompt_dir: str,
    max_questions: int | None,
    topk: int,
    trace_name: str,
    store: MemoryStore,
    add_snapshot: list[dict],
    shared_add_dir: Path,
) -> dict:
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / mode,
        search_mode="vector",
    )
    result = _new_result(
        dataset_path=dataset_path,
        add_model=add_model,
        mode=mode,
        max_units=None,
        max_questions=max_questions,
        topk=topk,
        config=config,
        extra={
            "add_kind": "reused_shared_bucket_add",
            "shared_add_dir": str(shared_add_dir),
        },
    )
    result.add_snapshot = add_snapshot
    run_dir = runner._run_dir(add_model, f"{conversation.dataset_name}_{trace_name}")
    runner._flush_outputs(run_dir, result)
    runner._run_qa(
        conversation,
        store,
        clients["search"],
        clients["answer"],
        clients["eval"],
        clients["embedding"],
        result,
        run_dir,
        max_questions=max_questions,
    )
    _finalize(result, runner, run_dir)
    return _summary(mode, run_dir, result, None, add_reused=True, shared_add_dir=shared_add_dir)


def _make_clients(config: V6Config, add_model: str) -> dict:
    return {
        "add": OpenAICompatibleChatClient(config.add_api_key, config.add_api_base, add_model, max_retries=10),
        "search": OpenAICompatibleChatClient(
            config.search_answer_api_key,
            config.search_answer_api_base,
            config.search_model,
            max_retries=10,
        ),
        "answer": OpenAICompatibleChatClient(
            config.search_answer_api_key,
            config.search_answer_api_base,
            config.answer_model,
            max_retries=10,
        ),
        "eval": OpenAICompatibleChatClient(
            config.evaluator_api_key,
            config.evaluator_api_base,
            config.evaluator_model,
            max_retries=10,
        ),
        "embedding": OpenAICompatibleEmbeddingClient(
            config.embedding_api_key,
            config.embedding_api_base,
            config.embedding_model,
            dimensions=config.embedding_dimensions,
            max_input_chars=4000,
            batch_size=4,
            max_retries=10,
        ),
    }


def _new_result(
    *,
    dataset_path: Path,
    add_model: str,
    mode: str,
    max_units: int | None,
    max_questions: int | None,
    topk: int,
    config: V6Config,
    extra: dict | None = None,
) -> BenchmarkResult:
    timings = {
        "started_at": time.time(),
        "dataset_path": str(dataset_path),
        "add_model": add_model,
        "mode": mode,
        "max_units": max_units,
        "max_questions": max_questions,
        "topk": topk,
        "search_mode": "vector",
        "search_source_unit": config.search_source_unit,
        "search_top_k": config.search_top_k,
        "search_source_top_k": config.search_source_top_k,
        "answer_include_memory": config.answer_include_memory,
        "search_concurrency": config.search_concurrency,
        "answer_concurrency": config.answer_concurrency,
        "eval_concurrency": config.eval_concurrency,
    }
    if extra:
        timings.update(extra)
    return BenchmarkResult(timings=timings)


def _final_store_row(conversation: AdaptedConversation, add_model: str, mode: str, store: MemoryStore) -> dict:
    return {
        "dataset": conversation.dataset_name,
        "conversation_id": conversation.conversation_id,
        "conversation_index": 0,
        "add_model": add_model,
        "mode": mode,
        "type": "final_store",
        "store": store.to_dict(),
    }


def _finalize(result: BenchmarkResult, runner: BucketBenchmarkRunner, run_dir: Path) -> None:
    result.timings["finished_at"] = time.time()
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
    runner._flush_outputs(run_dir, result)


def _summary(
    mode: str,
    run_dir: Path,
    result: BenchmarkResult,
    max_units: int | None,
    *,
    add_reused: bool,
    shared_add_dir: Path | None = None,
) -> dict:
    summary_path = run_dir / "score_summary_answerhistory.json"
    score_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    payload = {
        "mode": mode,
        "run_dir": str(run_dir),
        "score_summary": score_summary,
        "units": max_units,
        "questions": len(result.evaluation_metrics),
        "add_reused": add_reused,
    }
    if shared_add_dir is not None:
        payload["shared_add_dir"] = str(shared_add_dir)
    return payload


def _apply_mode_env(mode: str, topk: int) -> None:
    spec = MODE_SPECS[mode]
    topk_text = str(topk)
    for key, value in spec.items():
        if value is None:
            os.environ[key] = topk_text
        else:
            os.environ[key] = value


def _resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _trace_name(dataset_path: Path) -> str:
    stem = dataset_path.stem
    if stem.endswith("_final"):
        return stem[: -len("_final")]
    return stem


if __name__ == "__main__":
    main()
