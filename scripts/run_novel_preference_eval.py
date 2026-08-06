"""Blind pairwise preference evaluation for completed interactive-novel memory writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.env_config import V6Config
from memory_system.llm_client import OpenAICompatibleChatClient, parse_json_object
from scripts.run_sft_novel_round2 import load_interactive_novel_conversations


VARIANTS = {
    "round2_4omini": Path("outputs/sft_novel_round2"),
    "round2_opus": Path("outputs/sft_novel_round2_claude_opus"),
    "freeform_4omini": Path("outputs/interactive_novel_freeform_gpt4omini"),
    "freeform_opus": Path("outputs/interactive_novel_freeform_claude_opus"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind pairwise preference evaluation for novel memory writes.")
    parser.add_argument("--env", default=".env")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/Users/anitaleungxx/Desktop/sft_filter/data/novel_trajs_min10"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/novel_write_preference_sample5"))
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--request-gap-seconds", type=float, default=0.0)
    parser.add_argument("--reuse-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conversations = {item.conversation_id: item for item in load_interactive_novel_conversations(args.input_dir)}
    stores = _load_stores(conversations)
    selected = _sample_trace_ids(sorted(conversations), args.sample_count, args.seed)
    pairs = list(combinations(VARIANTS, 2))
    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_json(
        args.output_root / "manifest.json",
        {
            "method": "blind_pairwise_preference",
            "judge_model_source": "EVALUATOR_MODEL from .env",
            "selection": {"sample_count": args.sample_count, "seed": args.seed, "trajectory_ids": selected},
            "variants": list(VARIANTS),
            "comparisons_per_trajectory": len(pairs),
            "criteria": ["faithfulness", "coverage", "memory_utility"],
            "note": "The judge sees candidates only as A/B; the A/B order is deterministically randomized per comparison.",
        },
    )
    jobs = [
        (trajectory_id, left, right)
        for trajectory_id in selected
        for left, right in pairs
    ]
    print(json.dumps({"event": "plan", "traces": selected, "comparisons": len(jobs)}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    config = V6Config.from_env(args.env)
    completed = _load_completed(args.output_root) if args.reuse_completed else {}
    results: list[dict[str, Any]] = list(completed.values())
    pending = [job for job in jobs if _job_key(*job) not in completed]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                _judge_one, job, conversations, stores, config, args.seed, args.request_gap_seconds
            ): job
            for job in pending
        }
        for future in as_completed(futures):
            trajectory_id, left, right = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "job_key": _job_key(trajectory_id, left, right),
                    "trajectory_id": trajectory_id,
                    "variant_left": left,
                    "variant_right": right,
                    "status": "failed",
                    "error": str(exc),
                }
            results.append(result)
            _write_outputs(args.output_root, results, selected)
            print(json.dumps({"event": "comparison_done", **result}, ensure_ascii=False), flush=True)
    _write_outputs(args.output_root, results, selected)


def _load_stores(conversations: dict[str, Any]) -> dict[str, dict[str, str]]:
    stores: dict[str, dict[str, str]] = {variant: {} for variant in VARIANTS}
    missing: list[str] = []
    for variant, root in VARIANTS.items():
        for trajectory_id in conversations:
            path = root / trajectory_id / "final_store.json"
            if not path.exists():
                missing.append(str(path))
                continue
            stores[variant][trajectory_id] = _format_store(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise SystemExit("missing completed stores:\n" + "\n".join(missing))
    return stores


def _format_store(store: dict[str, Any]) -> str:
    by_turn: dict[str, list[str]] = {}
    unassigned: list[str] = []
    for memory in store.get("memories", []):
        for child in memory.get("data", {}).get("content", []):
            text = str(child.get("text", "")).strip()
            if not text:
                continue
            source_ids = [str(item) for item in child.get("source_ids", [])]
            turns = sorted({item.split(":T", 1)[1].split(":", 1)[0] for item in source_ids if ":T" in item})
            if turns:
                by_turn.setdefault(turns[0], []).append(text)
            else:
                unassigned.append(text)
    blocks = [f"[Session T{turn}]\n" + "\n".join(items) for turn, items in sorted(by_turn.items())]
    if unassigned:
        blocks.append("[No source session]\n" + "\n".join(unassigned))
    return "\n\n".join(blocks)


def _format_source(conversation: Any) -> str:
    blocks = []
    for unit in conversation.units:
        messages = "\n".join(f"{message.speaker}: {message.text}" for message in unit.messages)
        blocks.append(f"[Session {unit.unit_id}]\n{messages}")
    return "\n\n".join(blocks)


def _judge_one(
    job: tuple[str, str, str],
    conversations: dict[str, Any],
    stores: dict[str, dict[str, str]],
    config: V6Config,
    seed: int,
    request_gap_seconds: float,
) -> dict[str, Any]:
    trajectory_id, left, right = job
    ordered = [left, right]
    order_seed = int(hashlib.sha256(f"{seed}:{trajectory_id}:{left}:{right}".encode()).hexdigest()[:8], 16)
    random.Random(order_seed).shuffle(ordered)
    candidate_a, candidate_b = ordered
    prompt = _judge_prompt(
        _format_source(conversations[trajectory_id]),
        stores[candidate_a][trajectory_id],
        stores[candidate_b][trajectory_id],
    )
    client = OpenAICompatibleChatClient(
        config.evaluator_api_key, config.evaluator_api_base, config.evaluator_model, timeout_s=180, max_retries=4
    )
    started_at = time.time()
    response = None
    parse_error: Exception | None = None
    for attempt in range(3):
        retry_note = (
            ""
            if attempt == 0
            else "\n\nYour previous response was malformed. Return only a valid JSON object with winner, confidence, and scores; omit reason entirely."
        )
        response = client.complete(prompt + retry_note, temperature=0.0, max_tokens=700)
        try:
            parsed = _parse_verdict(response.text)
            break
        except (ValueError, json.JSONDecodeError) as exc:
            parse_error = exc
    else:
        raise RuntimeError(f"judge response could not be parsed after 3 attempts: {parse_error}")
    assert response is not None
    if request_gap_seconds:
        time.sleep(request_gap_seconds)
    winner_label = parsed["winner"]
    winner_variant = {"A": candidate_a, "B": candidate_b}.get(winner_label, "tie")
    return {
        "job_key": _job_key(trajectory_id, left, right),
        "trajectory_id": trajectory_id,
        "variant_left": left,
        "variant_right": right,
        "blind_order": {"A": candidate_a, "B": candidate_b},
        "winner_label": winner_label,
        "winner_variant": winner_variant,
        "confidence": parsed["confidence"],
        "scores_by_variant": {
            candidate_a: parsed["scores"]["A"],
            candidate_b: parsed["scores"]["B"],
        },
        "reason": parsed["reason"],
        "raw_judge_response": response.text,
        "judge_elapsed_ms": response.elapsed_ms,
        "wall_elapsed_seconds": time.time() - started_at,
        "status": "completed",
    }


def _judge_prompt(source: str, candidate_a: str, candidate_b: str) -> str:
    return f"""You are a blind evaluator of memory writes for an interactive novel. Compare Candidate A and Candidate B against the full source trace.

The source labels are fixed: speakerA is the player's input/choice; speakerB is narration/game engine, not a story character. A player attempt does not prove an outcome: narration determines what happened. Quoted dialogue in narration belongs to the actual character when clear.

Judge only memory quality. Do not prefer a candidate for headings, Markdown, tags, length, or apparent system style. Prefer supported, useful information. Penalize invented details, speculative interpretations stated as fact, wrong character attribution, treating choice as outcome, duplication, and preserving decorative prose that will distract retrieval.

Score each candidate from 1 to 5 on: faithfulness (no unsupported claims), coverage (important events, states, relations and clues retained), and memory_utility (specific, searchable, concise enough for later QA). Then choose the better overall candidate, or tie only when the difference is genuinely negligible.

Return one JSON object only. `confidence` must be a number from 0.0 to 1.0:
{{"winner":"A|B|tie","confidence":0.0,"scores":{{"A":{{"faithfulness":1,"coverage":1,"memory_utility":1}},"B":{{"faithfulness":1,"coverage":1,"memory_utility":1}}}},"reason":"brief evidence-grounded explanation"}}

<source_trace>
{source}
</source_trace>

<candidate_A>
{candidate_a}
</candidate_A>

<candidate_B>
{candidate_b}
</candidate_B>"""


def _parse_verdict(raw: str) -> dict[str, Any]:
    payload = parse_json_object(raw)
    winner = str(payload.get("winner", "")).strip().upper()
    if winner not in {"A", "B", "TIE"}:
        raise ValueError(f"invalid winner: {winner!r}")
    scores: dict[str, dict[str, int]] = {}
    for label in ("A", "B"):
        item = payload.get("scores", {}).get(label, {})
        scores[label] = {}
        for metric in ("faithfulness", "coverage", "memory_utility"):
            value = int(item.get(metric))
            if not 1 <= value <= 5:
                raise ValueError(f"invalid {label}.{metric}: {value}")
            scores[label][metric] = value
    confidence = float(payload.get("confidence", 0))
    # Some OpenAI-compatible judges emit a five-point confidence despite the prompt.
    if 1 < confidence <= 5:
        confidence /= 5
    if not 0 <= confidence <= 1:
        raise ValueError(f"invalid confidence: {confidence}")
    return {"winner": winner, "confidence": confidence, "scores": scores, "reason": str(payload.get("reason", "")).strip()}


def _sample_trace_ids(trace_ids: list[str], count: int, seed: int) -> list[str]:
    if not 1 <= count <= len(trace_ids):
        raise SystemExit(f"sample-count must be between 1 and {len(trace_ids)}")
    return sorted(random.Random(seed).sample(trace_ids, count))


def _job_key(trajectory_id: str, left: str, right: str) -> str:
    return f"{trajectory_id}__{left}__{right}"


def _load_completed(output_root: Path) -> dict[str, dict[str, Any]]:
    path = output_root / "comparisons.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["job_key"]: row for row in rows if row.get("status") == "completed"}


def _write_outputs(output_root: Path, results: list[dict[str, Any]], selected: list[str]) -> None:
    results.sort(key=lambda row: row["job_key"])
    _write_json(output_root / "comparisons.json", results)
    completed = [row for row in results if row.get("status") == "completed"]
    variants = {name: {"wins": 0, "losses": 0, "ties": 0, "comparisons": 0, "score_total": {m: 0 for m in ("faithfulness", "coverage", "memory_utility")}} for name in VARIANTS}
    pairwise: dict[str, dict[str, int]] = {}
    for row in completed:
        left, right = row["variant_left"], row["variant_right"]
        key = f"{left}__vs__{right}"
        pairwise.setdefault(key, {left: 0, right: 0, "tie": 0})
        winner = row["winner_variant"]
        for name in (left, right):
            variants[name]["comparisons"] += 1
            for metric, value in row["scores_by_variant"][name].items():
                variants[name]["score_total"][metric] += value
        if winner == "tie":
            variants[left]["ties"] += 1
            variants[right]["ties"] += 1
            pairwise[key]["tie"] += 1
        else:
            loser = right if winner == left else left
            variants[winner]["wins"] += 1
            variants[loser]["losses"] += 1
            pairwise[key][winner] += 1
    for stats in variants.values():
        n = stats["comparisons"]
        stats["mean_scores"] = {metric: total / n if n else None for metric, total in stats.pop("score_total").items()}
    _write_json(
        output_root / "summary.json",
        {
            "selected_trajectories": selected,
            "comparison_count_planned": len(selected) * 6,
            "comparison_count_completed": len(completed),
            "comparison_count_failed": len(results) - len(completed),
            "variants": variants,
            "pairwise_wins": pairwise,
            "limitation": "Five randomly sampled traces are a directional qualitative preference test, not a population-level benchmark.",
        },
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
