"""Run an isolated compact/canonical writer experiment with GPT-4o.

This module deliberately patches only its worker process.  Existing Round 2
experiments continue to use the unmodified writer and prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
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
SCHEME_NAME = "compact_canonical_v3"
REFINED_STORY_DATASET = "trace_qa_new/refined/story_refined.json"
REFINED_STORY_INDICES = {
    "story_trace1": 0,
    "story_trace3": 1,
    "story_trace5": 2,
    "story_trace6": 3,
}
MAX_FACTS_PER_UNIT = 12
MAX_FACTS_PER_PARENT_PER_UNIT = 4
_TAG_FACT_KEY = re.compile(r"^\[fact_key=([^\]]+)\]")
# Keep dots until parent canonicalization can separate owner from predicate.
_NON_KEY = re.compile(r"[^a-z0-9_.\-|]+")


def compact_canonical_prompt() -> str:
    """Prompt for a compact fact layer with deterministic parent ownership."""
    return f"""You are the sole writer for a six-bucket QA memory system.

Return only {{"facts": [...]}}. Write no parent ids, child ids, actions, tags or
nested content: local code creates the parent-child structure.

## Parent versus child

A parent is a stable container, identified only by `bucket_type` + `bucket_key`.
A child is one atomic fact inside that container, identified by `fact_key`.
Never put an attribute, event predicate, date, or value in bucket_key.

For profile, preference, timeline, and evidence, `bucket_key` must be the canonical
owner only: `alice`, not `alice.job`; `paz`, not `paz.visit.dark_street`. Put the
specific property in fact_key: `alice.job`, `paz.visit.dark_street`.
For relationship, use a stable ordered pair such as `alice|bob`; for list, use the
named collection such as `alice.visited_cities`. Reuse a retrieved parent key exactly
when it denotes the same owner. `speakerA`, player, protagonist, and "you" all mean
`player_protagonist`; never use speakerB as a story entity.

## Compact, non-duplicative evidence

Keep only facts that can answer a likely later who/what/when/where/why/yes-no
question: identity, relationship, explicit preference, goal, state change, outcome,
important action, named clue, object, location, number, date, negation, or uncertainty.
Discard atmosphere, body language, decorative appearance, scene staging, repeated
paraphrases, and incidental objects. One proposition belongs in one owner bucket only.

Return at most {MAX_FACTS_PER_UNIT} facts for the whole current turn and normally at
most {MAX_FACTS_PER_PARENT_PER_UNIT} for one parent. Prefer the most answer-bearing
facts. If two sentences say the same thing, emit one child with all supporting
source_ids. Do not split a single simple proposition into summary plus duplicate detail.

## Buckets

- profile: stable identity, role, background, durable ability or durable goal.
- timeline: explicit action, event, attempt, plan, outcome, or state transition.
- preference: explicit like, dislike, interest, attitude, or recurring habit.
- relationship: explicit family, friendship, professional, group, or partner edge.
- evidence: an important residual observation, attributed claim, clue, rule, or object fact.
- list: an explicit persistent named collection, not a list of incidental scene objects.

Each fact must have a matching kind: profile; current_state/transition/event/plan/attempt;
preference/habit; relationship; evidence/observation/rule; or list. Preserve whether a
claim is observed, reported, planned, hypothetical, current, historical, pending or
resolved. A player attempt is not an outcome unless narration confirms it.

Every fact must include a directly supporting source id from current_turn. Use this
exact schema:
{{"bucket_type":"one of the six","bucket_key":"canonical parent owner","fact_key":"owner.predicate or event-specific key","kind":"allowed kind","status":"observed|asserted|reported|planned|hypothetical","validity":"current|historical|pending|resolved|unknown","text":"short self-contained sentence","source_ids":["current message id"]}}
"""


def _clean_key(value: Any) -> str:
    text = str(value or "").strip().casefold()
    text = text.replace(" ", "_")
    text = _NON_KEY.sub("_", text).strip("_")
    return text


def _canonical_owner(raw_fact: dict[str, Any]) -> str:
    """Make semantic child paths unable to become profile-like parent keys."""
    bucket = _clean_key(raw_fact.get("bucket_type", raw_fact.get("bucket", "evidence")))
    raw_owner = _clean_key(raw_fact.get("bucket_key", raw_fact.get("owner_key", "")))
    fact_key = _clean_key(raw_fact.get("fact_key", ""))
    aliases = {
        "speakera": "player_protagonist",
        "speaker_a": "player_protagonist",
        "player": "player_protagonist",
        "protagonist": "player_protagonist",
        "you": "player_protagonist",
        "speakerb": "story_event",
        "speaker_b": "story_event",
    }
    raw_owner = aliases.get(raw_owner, raw_owner)
    if bucket in {"profile", "preference", "timeline", "evidence"}:
        # The first segment of a stable subject.predicate fact key is the parent.
        fact_owner = fact_key.split(".", 1)[0] if "." in fact_key else ""
        raw_owner_root = raw_owner.split(".", 1)[0]
        if fact_owner and (not raw_owner or raw_owner == fact_key or raw_owner_root == fact_owner):
            return aliases.get(fact_owner, fact_owner)
        if "." in raw_owner:
            return aliases.get(raw_owner_root, raw_owner_root)
    return raw_owner or "topic"


def compact_facts(facts: list[Any]) -> list[dict[str, Any]]:
    """Canonicalize owners and bound a model response before memory construction."""
    compacted: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    per_parent: Counter[tuple[str, str]] = Counter()
    for raw in facts:
        if not isinstance(raw, dict):
            continue
        item = deepcopy(raw)
        bucket = _clean_key(item.get("bucket_type", item.get("bucket", "evidence"))) or "evidence"
        owner = _canonical_owner(item)
        fact_key = _clean_key(item.get("fact_key", ""))
        text = re.sub(r"\s+", " ", str(item.get("text", "")).strip())
        if not text:
            continue
        identity = (bucket, owner, fact_key, text.casefold())
        sources = item.get("source_ids", item.get("sources", []))
        if isinstance(sources, str):
            sources = [sources]
        if identity in seen:
            previous = seen[identity]
            previous_sources = list(previous.get("source_ids", []))
            previous["source_ids"] = list(dict.fromkeys(previous_sources + list(sources or [])))
            continue
        parent = (bucket, owner)
        if len(compacted) >= MAX_FACTS_PER_UNIT or per_parent[parent] >= MAX_FACTS_PER_PARENT_PER_UNIT:
            continue
        item["bucket_type"] = bucket
        item["bucket_key"] = owner
        item["text"] = text
        item["source_ids"] = list(sources or [])
        compacted.append(item)
        seen[identity] = item
        per_parent[parent] += 1
    return compacted


def _fact_key_from_child(child: Any) -> str:
    text = child.get("text", "") if isinstance(child, dict) else getattr(child, "text", "")
    match = _TAG_FACT_KEY.match(str(text))
    return match.group(1).casefold() if match else ""


def install_experimental_writer_patch() -> None:
    """Patch only this interpreter so missed retrieval cannot duplicate a known child."""
    from memory_system import writers
    from memory_system.store import MemoryStore

    original_flat = writers._flat_facts_to_operations
    original_add = MemoryStore._apply_add

    def patched_flat(
        facts: list[Any],
        retrieved_memory: dict[str, list[dict]],
        current_turn: Any,
        allowed: set[str],
        bucket_for_kind: dict[str, str],
    ) -> list[dict[str, Any]]:
        return original_flat(compact_facts(facts), retrieved_memory, current_turn, allowed, bucket_for_kind)

    def patched_add(self: Any, operation: Any) -> Any:
        existing = self.find_parent(operation.data.bucket_type, operation.data.bucket_key)
        if existing is None:
            return original_add(self, operation)
        existing_by_key = {
            _fact_key_from_child(child): child.id
            for child in existing.data.content
            if _fact_key_from_child(child)
        }
        operation.id = existing.id
        operation.data.action = "UPDATE"
        for child in operation.data.content:
            if child.id != "null":
                continue
            fact_key = _fact_key_from_child({"text": child.text})
            if fact_key in existing_by_key:
                child.id = existing_by_key[fact_key]
        return self._apply_update(operation)

    writers._flat_facts_to_operations = patched_flat
    MemoryStore._apply_add = patched_add


def _self_test() -> None:
    from memory_system.models import MemoryRecord, SourceMessage
    from memory_system.store import MemoryStore

    raw = [
        {"bucket_type": "profile", "bucket_key": "alice.job", "fact_key": "alice.job", "kind": "profile", "text": "Alice is a doctor.", "source_ids": ["u1"]},
        {"bucket_type": "profile", "bucket_key": "alice.city", "fact_key": "alice.city", "kind": "profile", "text": "Alice lives in Shanghai.", "source_ids": ["u1"]},
    ]
    normalized = compact_facts(raw)
    assert [item["bucket_key"] for item in normalized] == ["alice", "alice"]
    assert len(compact_facts(raw * 10)) == 2
    install_experimental_writer_patch()
    store = MemoryStore()
    store.add_sources(
        [
            SourceMessage(id="u1", turn=1, role="user", text="Alice is a doctor."),
            SourceMessage(id="u2", turn=2, role="user", text="Alice is a lawyer."),
        ]
    )
    first = MemoryRecord.from_dict({"id": "null", "data": {"bucket_type": "profile", "bucket_key": "alice", "action": "ADD", "content": [{"id": "null", "text": "[fact_key=alice.job] [kind=profile] [status=observed] [validity=current] :: Alice is a doctor.", "source_ids": ["u1"]}]}})
    store.apply_operation(first)
    second = MemoryRecord.from_dict({"id": "null", "data": {"bucket_type": "profile", "bucket_key": "alice", "action": "ADD", "content": [{"id": "null", "text": "[fact_key=alice.job] [kind=profile] [status=observed] [validity=current] :: Alice is a lawyer.", "source_ids": ["u2"]}]}})
    store.apply_operation(second)
    assert len(store.memories) == 1
    assert len(store.memories[0].data.content) == 1
    child = store.memories[0].data.content[0]
    assert child.text.endswith("Alice is a lawyer.") and child.source_ids == ["u1", "u2"]
    _validate_refined_story_dataset()


def _validate_refined_story_dataset() -> None:
    """Fail fast if the requested refined story set is replaced by an MCQ export."""
    payload = json.loads((ROOT / REFINED_STORY_DATASET).read_text(encoding="utf-8"))
    counts = [len(item.get("qa", [])) for item in payload if isinstance(item, dict)]
    has_options = any(
        question.get("option")
        for item in payload
        if isinstance(item, dict)
        for question in item.get("qa", [])
        if isinstance(question, dict)
    )
    if counts != [21, 38, 33, 85] or has_options:
        raise RuntimeError(
            "expected the 177-question free-response refined story dataset "
            f"(got counts={counts}, has_options={has_options})"
        )


def _configure_worker(args: argparse.Namespace) -> Any:
    from memory_system.env_config import load_env

    load_env(args.env)
    if not os.getenv("SEARCH_ANSWER_API_KEY") or not os.getenv("SEARCH_ANSWER_API_BASE"):
        raise RuntimeError("GPT-4o writer requires SEARCH_ANSWER_API_KEY and SEARCH_ANSWER_API_BASE")
    os.environ["ADD_API_KEY"] = os.environ["SEARCH_ANSWER_API_KEY"]
    os.environ["ADD_API_BASE"] = os.environ["SEARCH_ANSWER_API_BASE"]
    os.environ["ADD_MODELS"] = args.write_model
    os.environ["ANSWER_MODEL"] = args.answer_model
    os.environ["V6_ANSWER_STRIP_MCQ"] = "0"
    os.environ["V6_ADD_TIMEOUT_S"] = str(args.request_timeout_s)
    install_experimental_writer_patch()

    import scripts.run_write_ablation as ablation

    if args.story_dataset == "refined":
        _validate_refined_story_dataset()
        for job, index in REFINED_STORY_INDICES.items():
            if job in args.jobs:
                ablation.JOBS[job] = {
                    "dataset": REFINED_STORY_DATASET,
                    "conversation_index": index,
                    "strip_mcq": False,
                }

    # The normal answer prompt is required for this experiment.
    for job in args.jobs:
        ablation.JOBS[job]["strip_mcq"] = False
    ablation._coordinated_v2_prompt = compact_canonical_prompt
    return ablation


def _run_worker(args: argparse.Namespace) -> int:
    if len(args.jobs) != 1:
        raise SystemExit("--worker requires exactly one job")
    ablation = _configure_worker(args)
    job = args.jobs[0]
    argv = [
        "run_write_ablation.py", "--env", args.env,
        "--output-root", str(args.output_root / "_runs" / job),
        "--schemes", "refine_v2_coverage_chain", "--jobs", job,
        "--modes", "memory_only", "--add-model", args.write_model,
        "--add-bucket-concurrency", "1", "--downstream-concurrency", str(args.downstream_concurrency),
        "--topk", str(args.topk),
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


def _write_summary(output_root: Path, args: argparse.Namespace, workers: list[dict[str, Any]]) -> None:
    runs: list[dict[str, Any]] = []
    for job in args.jobs:
        path = output_root / "_runs" / job / "summary.json"
        if path.exists():
            runs.extend(json.loads(path.read_text(encoding="utf-8")).get("runs", []))
    payload = {
        "experiment": SCHEME_NAME,
        "writer_model": args.write_model,
        "answer_model": args.answer_model,
        "story_dataset": args.story_dataset,
        "answer_prompt": "standard",
        "retrieval": "dense memory_only top-k=" + str(args.topk),
        "limits": {"facts_per_unit": MAX_FACTS_PER_UNIT, "facts_per_parent_per_unit": MAX_FACTS_PER_PARENT_PER_UNIT},
        "jobs": args.jobs,
        "workers": sorted(workers, key=lambda row: row["job"]),
        "runs": runs,
    }
    (output_root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_coordinator(args: argparse.Namespace) -> int:
    args.output_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.output_root / "compact_canonical_prompt.txt"
    prompt_path.write_text(compact_canonical_prompt() + "\n", encoding="utf-8")
    logs = args.output_root / "logs"
    logs.mkdir(exist_ok=True)

    def run_one(job: str) -> dict[str, Any]:
        command = [sys.executable, "-u", "-m", "scripts.run_gpt4o_compact_round3_qa", "--worker", "--env", args.env, "--output-root", str(args.output_root), "--jobs", job, "--write-model", args.write_model, "--answer-model", args.answer_model, "--story-dataset", args.story_dataset, "--topk", str(args.topk), "--downstream-concurrency", str(args.downstream_concurrency), "--request-timeout-s", str(args.request_timeout_s)]
        if args.max_units is not None:
            command.extend(["--max-units", str(args.max_units)])
        if args.max_questions is not None:
            command.extend(["--max-questions", str(args.max_questions)])
        if args.force_restart:
            command.append("--force-restart")
        started = time.time()
        log_path = logs / f"{job}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        return {"job": job, "returncode": completed.returncode, "elapsed_seconds": round(time.time() - started, 2), "log": str(log_path)}

    workers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_jobs, len(args.jobs)))) as executor:
        futures = {executor.submit(run_one, job): job for job in args.jobs}
        for future in as_completed(futures):
            result = future.result()
            workers.append(result)
            _write_summary(args.output_root, args, workers)
            print(json.dumps({"event": "worker_done", **result}, ensure_ascii=False), flush=True)
    _write_summary(args.output_root, args, workers)
    return 0 if all(row["returncode"] == 0 for row in workers) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run isolated compact canonical GPT-4o writer/answer QA.")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/gpt4o_compact_canonical_round3"))
    parser.add_argument("--jobs", default=",".join(DEFAULT_JOBS))
    parser.add_argument("--write-model", default="gpt-4o")
    parser.add_argument("--answer-model", default="gpt-4o")
    parser.add_argument(
        "--story-dataset",
        choices=("refined", "legacy"),
        default="refined",
        help="Use the 177-question free-response refined story set by default.",
    )
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--parallel-jobs", type=int, default=1)
    parser.add_argument("--downstream-concurrency", type=int, default=2)
    parser.add_argument("--request-timeout-s", type=int, default=180)
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--force-restart", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.jobs = [item.strip() for item in args.jobs.split(",") if item.strip()]
    unknown = sorted(set(args.jobs) - set(DEFAULT_JOBS))
    if unknown:
        parser.error(f"unknown jobs: {unknown}")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        _self_test()
        print(json.dumps({"status": "self_test_passed"}))
        return
    raise SystemExit(_run_worker(args) if args.worker else _run_coordinator(args))


if __name__ == "__main__":
    main()
