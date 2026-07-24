from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.benchmark_runner import BenchmarkResult, BucketBenchmarkRunner
from memory_system.env_config import V6Config
from memory_system.llm_client import OpenAICompatibleChatClient
from memory_system.semantic import OpenAICompatibleEmbeddingClient
from memory_system.source_adapters import adapter_for_path
from memory_system.store import MemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun downstream QA from an existing final_store snapshot.")
    parser.add_argument("--snapshot-run-dir", required=True)
    parser.add_argument("--data-root", default="test_data")
    parser.add_argument("--dataset", default="locomo_refined.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env", default=".env")
    parser.add_argument("--add-model", default="claude-opus-4-7")
    parser.add_argument("--conversation-index", type=int, default=0)
    parser.add_argument("--search-mode", choices=["vector", "llm"], default="vector")
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--run-name", help="optional output subdirectory name under model/")
    args = parser.parse_args()

    config = V6Config.from_env(args.env)
    dataset_path = Path(args.data_root) / args.dataset
    conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=args.conversation_index + 1)
    conversation = conversations[args.conversation_index]
    store = _load_final_store(Path(args.snapshot_run_dir), conversation.conversation_id)

    runner = BucketBenchmarkRunner(config=config, output_dir=args.output_dir, search_mode=args.search_mode)
    result = BenchmarkResult(
        add_snapshot=[
            {
                "dataset": conversation.dataset_name,
                "conversation_id": conversation.conversation_id,
                "conversation_index": args.conversation_index,
                "add_model": args.add_model,
                "type": "reused_final_store",
                "source_run_dir": args.snapshot_run_dir,
                "store": store.to_dict(),
            }
        ],
        timings={
            "started_at": time.time(),
            "dataset_path": str(dataset_path),
            "add_model": args.add_model,
            "conversation_index": args.conversation_index,
            "search_mode": args.search_mode,
            "reused_add_snapshot": args.snapshot_run_dir,
        },
    )

    search_client = OpenAICompatibleChatClient(
        config.search_answer_api_key,
        config.search_answer_api_base,
        config.search_model,
        max_retries=10,
    )
    answer_client = OpenAICompatibleChatClient(
        config.search_answer_api_key,
        config.search_answer_api_base,
        config.answer_model,
        max_retries=10,
    )
    eval_client = OpenAICompatibleChatClient(
        config.evaluator_api_key,
        config.evaluator_api_base,
        config.evaluator_model,
        max_retries=10,
    )
    embedding_client = OpenAICompatibleEmbeddingClient(
        config.embedding_api_key,
        config.embedding_api_base,
        config.embedding_model,
        dimensions=config.embedding_dimensions,
        max_input_chars=4000,
        batch_size=4,
        max_retries=10,
    )

    run_name = args.run_name or conversation.dataset_name
    run_dir = runner._run_dir(args.add_model, run_name)
    runner._flush_outputs(run_dir, result)
    runner._run_qa(
        conversation,
        store,
        search_client,
        answer_client,
        eval_client,
        embedding_client,
        result,
        run_dir,
        max_questions=args.max_questions,
    )
    result.timings["finished_at"] = time.time()
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
    runner._flush_outputs(run_dir, result)
    print(json.dumps({"run_dir": str(run_dir), "count": len(result.evaluation_metrics)}, ensure_ascii=False))


def _load_final_store(run_dir: Path, conversation_id: str) -> MemoryStore:
    snapshots = json.loads((run_dir / "add_snapshot.json").read_text(encoding="utf-8"))
    for item in reversed(snapshots):
        if item.get("conversation_id") != conversation_id:
            continue
        if item.get("type") in {"final_store", "reused_final_store"} and "store" in item:
            return MemoryStore.from_dict(item["store"])
    raise RuntimeError(f"final_store not found for conversation_id={conversation_id} in {run_dir}")


if __name__ == "__main__":
    main()
