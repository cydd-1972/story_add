from __future__ import annotations

import argparse
import json
import os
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
    parser = argparse.ArgumentParser(description="LoCoMo Add with gpt-4o-mini for selected conversations.")
    parser.add_argument("--data-root", default="test_data")
    parser.add_argument("--dataset", default="locomo_refined.json")
    parser.add_argument("--output-dir", default="outputs/locomo_4omini_add")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--add-model", default="gpt-4o-mini")
    parser.add_argument("--conversation-indices", default="0,1")
    parser.add_argument("--prompt-dir", default="prompts")
    parser.add_argument("--max-units", type=int, default=None)
    args = parser.parse_args()

    config = V6Config.from_env(args.env)
    dataset_path = Path(args.data_root) / args.dataset
    indices = [int(x.strip()) for x in args.conversation_indices.split(",") if x.strip()]
    need = max(indices) + 1
    conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=need)

    # gpt-4o-mini is available on the search/answer endpoint in this project.
    add_key = config.search_answer_api_key
    add_base = config.search_answer_api_base
    if args.add_model.startswith("claude") or args.add_model.startswith("gpt-5") or "gemini" in args.add_model:
        add_key = config.add_api_key
        add_base = config.add_api_base

    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=args.prompt_dir,
        output_dir=args.output_dir,
        search_mode="vector",
    )
    summaries = []
    for index in indices:
        conversation = conversations[index]
        print(
            json.dumps(
                {
                    "event": "add_start",
                    "conversation_index": index,
                    "conversation_id": conversation.conversation_id,
                    "sessions": len(conversation.units),
                    "add_model": args.add_model,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        result = BenchmarkResult(
            timings={
                "started_at": time.time(),
                "dataset_path": str(dataset_path),
                "add_model": args.add_model,
                "conversation_index": index,
                "conversation_id": conversation.conversation_id,
                "stage": "add_only",
            }
        )
        run_dir = runner._run_dir(args.add_model, f"{conversation.dataset_name}_conv{index + 1}")
        runner._flush_outputs(run_dir, result)

        add_client = OpenAICompatibleChatClient(add_key, add_base, args.add_model, max_retries=10)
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
        max_units = None if args.max_units in (None, 0) else args.max_units
        runner._run_add(conversation, store, add_client, embedding_client, result, run_dir, max_units=max_units)
        result.add_snapshot.append(
            {
                "dataset": conversation.dataset_name,
                "conversation_id": conversation.conversation_id,
                "conversation_index": index,
                "add_model": args.add_model,
                "type": "final_store",
                "store": store.to_dict(),
            }
        )
        result.timings["finished_at"] = time.time()
        result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
        result.timings["memory_parents"] = len(store.memories)
        result.timings["memory_children"] = sum(len(m.data.content) for m in store.memories)
        result.timings["sources"] = len(store.sources)
        runner._flush_outputs(run_dir, result)
        summary = {
            "conversation_index": index,
            "conversation_id": conversation.conversation_id,
            "run_dir": str(run_dir),
            "memory_parents": len(store.memories),
            "memory_children": sum(len(m.data.content) for m in store.memories),
            "sources": len(store.sources),
            "elapsed_ms": result.timings["elapsed_ms"],
        }
        summaries.append(summary)
        print(json.dumps({"event": "add_done", **summary}, ensure_ascii=False), flush=True)

    print(json.dumps({"runs": summaries}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
