from __future__ import annotations

import argparse
import json
from pathlib import Path

from memory_system import MemoryStore
from memory_system.benchmark_runner import run_default_benchmark
from memory_system.models import MemoryRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Novel bucket memory system")
    subparsers = parser.add_subparsers(dest="command", required=True)

    apply = subparsers.add_parser("apply", help="apply writer operations from JSONL")
    apply.add_argument("--store", default="memory_store.json")
    apply.add_argument("--operations", required=True, help="JSONL file with writer outputs")

    benchmark = subparsers.add_parser("benchmark", help="run adapter-based four-bucket benchmark")
    benchmark.add_argument("--data-root", default="test_data", help="directory containing benchmark datasets")
    benchmark.add_argument("--output-dir", default="outputs/benchmark", help="benchmark output directory")
    benchmark.add_argument("--prompt-dir", default="prompts", help="bucket prompt directory")
    benchmark.add_argument("--env", default=".env", help="env file with model api config")
    benchmark.add_argument("--max-conversations", type=int, default=3)
    benchmark.add_argument("--max-units", type=int)
    benchmark.add_argument("--max-questions", type=int)
    benchmark.add_argument("--models", help="comma-separated add model list; defaults to ADD_MODELS")
    benchmark.add_argument("--search-mode", choices=["vector", "llm"], default="vector", help="retrieval mode for QA")
    benchmark.add_argument("--datasets", help="comma-separated dataset filenames to run")

    args = parser.parse_args()
    if args.command == "apply":
        run_apply(args)
    elif args.command == "benchmark":
        run_benchmark(args)


def run_apply(args: argparse.Namespace) -> None:
    store = MemoryStore.load(args.store)
    applied = 0
    for line in Path(args.operations).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        operation = MemoryRecord.from_dict(json.loads(line))
        if store.apply_operation(operation) is not None:
            applied += 1
    store.save(args.store)
    print(json.dumps({"applied_operations": applied, "store": args.store}, ensure_ascii=False))


def run_benchmark(args: argparse.Namespace) -> None:
    models = [item.strip() for item in args.models.split(",") if item.strip()] if args.models else None
    summaries = run_default_benchmark(
        data_root=args.data_root,
        output_dir=args.output_dir,
        prompt_dir=args.prompt_dir,
        max_conversations=args.max_conversations,
        max_units=args.max_units,
        max_questions=args.max_questions,
        models=models,
        env_path=args.env,
        search_mode=args.search_mode,
        datasets=[item.strip() for item in args.datasets.split(",") if item.strip()] if args.datasets else None,
    )
    print(json.dumps({"output_dir": args.output_dir, "runs": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
