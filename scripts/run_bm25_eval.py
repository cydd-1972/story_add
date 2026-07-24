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

# Reuse existing Add snapshots; only rerun Search/Answer/Eval.
JOBS = [
    {
        "name": "locomo_conv1",
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 0,
        "snapshot": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv1",
        "strip_mcq": False,
    },
    {
        "name": "locomo_conv2",
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 1,
        "snapshot": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv2",
        "strip_mcq": False,
    },
    {
        "name": "locomo_4omini_conv1",
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 0,
        "snapshot": "outputs/locomo_4omini_add/gpt-4o-mini/locomo_refined_conv1",
        "strip_mcq": False,
    },
    {
        "name": "locomo_4omini_conv2",
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 1,
        "snapshot": "outputs/locomo_4omini_add/gpt-4o-mini/locomo_refined_conv2",
        "strip_mcq": False,
    },
    {
        "name": "halumem_user0",
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 0,
        "snapshot": "outputs/halumem_user0/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user0_2f1f897e",
        "strip_mcq": False,
    },
    {
        "name": "halumem_user1",
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 1,
        "snapshot": "outputs/halumem_user1/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user1_8ece194a",
        "strip_mcq": False,
    },
    {
        "name": "halumem_4omini_user0",
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 0,
        "snapshot": "outputs/halumem_4omini_add/gpt-4o-mini/HaluMem-Medium_conv1",
        "strip_mcq": False,
    },
    {
        "name": "halumem_4omini_user1",
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 1,
        "snapshot": "outputs/halumem_4omini_add/gpt-4o-mini/HaluMem-Medium_conv2",
        "strip_mcq": False,
    },
    {
        "name": "story_trace1_nl",
        "dataset": "test_data/story_qa/results/trace1_final.json",
        "conversation_index": 0,
        "snapshot": "outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_trace1",
        "strip_mcq": True,
    },
    {
        "name": "story_trace3_nl",
        "dataset": "test_data/story_qa/results/trace3_final.json",
        "conversation_index": 0,
        "snapshot": "outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_trace3",
        "strip_mcq": True,
    },
    {
        "name": "story_trace5_nl",
        "dataset": "test_data/story_qa/results/trace5_final.json",
        "conversation_index": 0,
        "snapshot": "outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_trace5",
        "strip_mcq": True,
    },
    {
        "name": "story_trace6_nl",
        "dataset": "test_data/story_qa/results/trace6_final.json",
        "conversation_index": 0,
        "snapshot": "outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_trace6",
        "strip_mcq": True,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun 4 retrieval modes from Add snapshots (dense or BM25 sparse).")
    parser.add_argument("--output-root", default="outputs/bm25_eval")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--add-model", default="claude-opus-4-7")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--retrieval", choices=["dense", "sparse"], default="sparse")
    parser.add_argument("--jobs", default="", help="Comma-separated job names; default=all")
    parser.add_argument("--modes", default="raw_session,memory_only,mem_session,session_via_mem")
    parser.add_argument("--qa-mode-concurrency", type=int, default=2)
    parser.add_argument("--downstream-concurrency", type=int, default=4)
    parser.add_argument("--max-questions", type=int, default=None)
    args = parser.parse_args()

    os.environ["V6_RETRIEVAL"] = args.retrieval
    for key in (
        "V6_SEARCH_CONCURRENCY",
        "V6_ANSWER_CONCURRENCY",
        "V6_EVAL_CONCURRENCY",
        "V6_DOWNSTREAM_CONCURRENCY",
    ):
        os.environ[key] = str(args.downstream_concurrency)

    selected = [item.strip() for item in args.jobs.split(",") if item.strip()]
    jobs = [job for job in JOBS if not selected or job["name"] in selected]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    max_questions = None if args.max_questions in (None, 0) else args.max_questions

    all_summaries = []
    for job in jobs:
        print(json.dumps({"event": "job_start", "name": job["name"], "retrieval": args.retrieval}, ensure_ascii=False), flush=True)
        summaries = _run_job(
            job=job,
            modes=modes,
            output_root=Path(args.output_root),
            env_path=args.env,
            add_model=args.add_model,
            topk=args.topk,
            retrieval=args.retrieval,
            qa_mode_concurrency=max(1, args.qa_mode_concurrency),
            max_questions=max_questions,
        )
        all_summaries.extend(summaries)
        for summary in summaries:
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(json.dumps({"event": "job_done", "name": job["name"]}, ensure_ascii=False), flush=True)

    print(json.dumps({"runs": all_summaries}, ensure_ascii=False, indent=2), flush=True)


def _run_job(
    *,
    job: dict,
    modes: list[str],
    output_root: Path,
    env_path: str,
    add_model: str,
    topk: int,
    retrieval: str,
    qa_mode_concurrency: int,
    max_questions: int | None,
) -> list[dict]:
    dataset_path = _resolve(job["dataset"])
    snapshot_dir = _resolve(job["snapshot"])
    conversations = adapter_for_path(dataset_path).load(
        dataset_path, max_conversations=job["conversation_index"] + 1
    )
    conversation = conversations[job["conversation_index"]]
    store = _load_final_store(snapshot_dir, conversation.conversation_id)

    mode_configs: dict[str, V6Config] = {}
    for mode in modes:
        _apply_mode_env(mode, topk=topk, strip_mcq=bool(job["strip_mcq"]), retrieval=retrieval)
        mode_configs[mode] = V6Config.from_env(env_path)

    def _qa_job(mode: str) -> dict:
        return _run_mode(
            mode=mode,
            config=mode_configs[mode],
            conversation=conversation,
            conversation_index=job["conversation_index"],
            dataset_path=dataset_path,
            snapshot_dir=snapshot_dir,
            output_root=output_root / job["name"] / mode,
            add_model=add_model,
            store=MemoryStore.from_dict(store.to_dict()),
            job_name=job["name"],
            topk=topk,
            max_questions=max_questions,
            strip_mcq=bool(job["strip_mcq"]),
            retrieval=retrieval,
        )

    if qa_mode_concurrency <= 1 or len(modes) == 1:
        return [_qa_job(mode) for mode in modes]

    with ThreadPoolExecutor(max_workers=min(qa_mode_concurrency, len(modes))) as executor:
        futures = {executor.submit(_qa_job, mode): mode for mode in modes}
        by_mode = {}
        for future in as_completed(futures):
            mode = futures[future]
            by_mode[mode] = future.result()
        return [by_mode[mode] for mode in modes]


def _run_mode(
    *,
    mode: str,
    config: V6Config,
    conversation: AdaptedConversation,
    conversation_index: int,
    dataset_path: Path,
    snapshot_dir: Path,
    output_root: Path,
    add_model: str,
    store: MemoryStore,
    job_name: str,
    topk: int,
    max_questions: int | None,
    strip_mcq: bool,
    retrieval: str,
) -> dict:
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir="prompts",
        output_dir=output_root,
        search_mode="vector",
    )
    runner.prompt_dir = Path("prompts")
    result = BenchmarkResult(
        add_snapshot=[
            {
                "dataset": conversation.dataset_name,
                "conversation_id": conversation.conversation_id,
                "conversation_index": conversation_index,
                "add_model": add_model,
                "type": "reused_final_store",
                "source_run_dir": str(snapshot_dir),
                "store": store.to_dict(),
            }
        ],
        timings={
            "started_at": time.time(),
            "dataset_path": str(dataset_path),
            "add_model": add_model,
            "mode": mode,
            "job": job_name,
            "topk": topk,
            "retrieval": retrieval,
            "answer_strip_mcq": strip_mcq,
            "search_source_unit": config.search_source_unit,
            "search_top_k": config.search_top_k,
            "search_source_top_k": config.search_source_top_k,
            "answer_include_memory": config.answer_include_memory,
            "reused_add_snapshot": str(snapshot_dir),
        },
    )
    run_dir = runner._run_dir(add_model, job_name)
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
    result.timings["finished_at"] = time.time()
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
    runner._flush_outputs(run_dir, result)
    summary_path = run_dir / "score_summary_answerhistory.json"
    score = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "job": job_name,
        "mode": mode,
        "run_dir": str(run_dir),
        "score_summary": score,
        "questions": len(result.evaluation_metrics),
        "retrieval": retrieval,
        "answer_strip_mcq": strip_mcq,
    }


def _make_clients(config: V6Config, add_model: str) -> dict:
    return {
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


def _apply_mode_env(mode: str, topk: int, strip_mcq: bool, retrieval: str) -> None:
    os.environ["V6_RETRIEVAL"] = retrieval
    os.environ["V6_ANSWER_STRIP_MCQ"] = "1" if strip_mcq else "0"
    topk_text = str(topk)
    for key, value in MODE_SPECS[mode].items():
        os.environ[key] = topk_text if value is None else value


def _load_final_store(run_dir: Path, conversation_id: str) -> MemoryStore:
    snapshots = json.loads((run_dir / "add_snapshot.json").read_text(encoding="utf-8"))
    for item in reversed(snapshots):
        if item.get("conversation_id") != conversation_id:
            continue
        if item.get("type") in {"final_store", "reused_final_store"} and "store" in item:
            return MemoryStore.from_dict(item["store"])
    raise RuntimeError(f"final_store not found for conversation_id={conversation_id} in {run_dir}")


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


if __name__ == "__main__":
    main()
