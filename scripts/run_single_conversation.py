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
    parser = argparse.ArgumentParser(description="Run add + downstream QA for one adapted conversation.")
    parser.add_argument("--data-root", default="test_data")
    parser.add_argument("--dataset", default="locomo_refined.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env", default=".env")
    parser.add_argument("--add-model", default="claude-opus-4-7")
    parser.add_argument("--conversation-index", type=int, required=True)
    parser.add_argument("--search-mode", choices=["vector", "llm"], default="vector")
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--max-questions", type=int)
    args = parser.parse_args()

    config = V6Config.from_env(args.env)
    dataset_path = Path(args.data_root) / args.dataset
    conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=args.conversation_index + 1)
    conversation = conversations[args.conversation_index]

    runner = BucketBenchmarkRunner(config=config, output_dir=args.output_dir, search_mode=args.search_mode)
    result = BenchmarkResult(
        timings={
            "started_at": time.time(),
            "dataset_path": str(dataset_path),
            "add_model": args.add_model,
            "conversation_index": args.conversation_index,
            "conversation_id": conversation.conversation_id,
            "search_mode": args.search_mode,
        }
    )
    run_dir = runner._run_dir(args.add_model, f"{conversation.dataset_name}_conv{args.conversation_index + 1}")
    runner._flush_outputs(run_dir, result)

    add_client = OpenAICompatibleChatClient(config.add_api_key, config.add_api_base, args.add_model, max_retries=10)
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

    store = MemoryStore()
    runner._run_add(conversation, store, add_client, embedding_client, result, run_dir, max_units=args.max_units)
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
    result.add_snapshot.append(
        {
            "dataset": conversation.dataset_name,
            "conversation_id": conversation.conversation_id,
            "conversation_index": args.conversation_index,
            "add_model": args.add_model,
            "type": "final_store",
            "store": store.to_dict(),
        }
    )
    result.timings["finished_at"] = time.time()
    result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
    runner._flush_outputs(run_dir, result)
    print(json.dumps({"run_dir": str(run_dir), "count": len(result.evaluation_metrics)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
