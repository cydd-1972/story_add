from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.benchmark_runner import BenchmarkResult, BucketBenchmarkRunner
from memory_system.env_config import V6Config
from memory_system.source_adapters import AdaptedConversation, AdaptedMessage, AdaptedUnit
from memory_system.store import MemoryStore
from scripts.run_write_ablation import (
    CAPABILITY_BUCKETS,
    _apply_mode_env,
    _coordinated_v2_prompt,
    _make_clients,
    _prepare_env,
)


DEFAULT_INPUT_DIR = Path("/Users/anitaleungxx/Desktop/sft_filter/data/novel_trajs_min10")
DEFAULT_RUBRIC_DIR = Path(
    "/Users/anitaleungxx/Desktop/sft_filter/qwen-deepseek-rubric_v5_20260704_173400_min10"
)
DEFAULT_OUTPUT_ROOT = Path("outputs/sft_novel_round2")
SESSION_FILE_RE = re.compile(r"^(?P<traj>.+)\.turn-(?P<turn>\d+)\.json$")


INTERACTIVE_NOVEL_PROMPT = """
## Interactive-fiction role semantics

This dataset is an interactive novel, not an ordinary assistant chat. The message
labels have the following fixed meaning:

- `{speaker_a}` is speakerA, the player-side input. It usually selects an action,
  dialogue option, question or control instruction for the player-controlled
  protagonist. Save an actual in-world choice or utterance, but ignore engine
  startup text, UI boilerplate and instructions about how to generate the story.
- `{speaker_b}` is speakerB, the narrative engine. Its message describes canonical
  scene events, consequences, observations and dialogue by story characters.
  speakerB is not a character and must never become the subject of a memory.
- Second-person `you` in speakerB narration refers to the player-controlled
  protagonist. Link `you` to a named character only when the story explicitly
  establishes that identity; never create a character named speakerA or speakerB.
- Quoted dialogue inside speakerB belongs to the named or contextually explicit
  story character who speaks it, not to speakerB. Preserve who said what.

For each session, distinguish the player's selected action from the narrated
outcome. A choice, attempt or question is not proof that its intended result
happened; speakerB's consequence determines the observed outcome. Preserve
explicit uncertainty, lies, beliefs, suspicions, hypothetical branches and
reported claims with the correct status. Do not store pure atmosphere, prose
style, camera-like details, repeated body-language beats or decorative scene
objects unless they identify a clue, state change, relationship or later-answerable
event. Do preserve concrete character actions, discoveries, possessions, injuries,
locations, relationships, promises, goals, clues and causal premises.

Do not route every proposition to timeline merely because it appears inside a
narrative session. `bucket_type` and `kind` must agree with this strict mapping:

- profile: kind profile;
- timeline: kind current_state, transition, event, plan or attempt;
- preference: kind preference or habit;
- relationship: kind relationship;
- evidence: kind evidence, observation or rule;
- list: kind list.

Identity, occupation, durable background and ability remain profile even when
first revealed during an event. A quoted claim, clue, location description or
object detail remains evidence unless another owner above clearly applies. Use a
canonical entity/topic as bucket_key for each fact; never put unrelated people,
objects and world facts under a generic scene or current-turn parent.

Examples: `帕兹是战地记者` is profile/profile; `帕兹长期持有记者证` is
profile/profile; `罗英说卡琳娜住在暗街` is evidence/evidence with reported
status; `帕兹前往暗街` is timeline/event; `帕兹与敏特是朋友` is
relationship/relationship. A static fact first revealed in the current scene is
still static, not a timeline current_state.

Relationship edges require an explicit relationship label or unambiguous stated
affiliation. Never infer friend, lover, family, ally, superior/subordinate or
"significant person" merely because one character searches for, worries about,
photographs, remembers, meets, questions or speaks with another. A brief encounter
or conversation is an event/evidence fact, not a relationship edge.
Before emitting a relationship fact, verify that the source itself contains an
explicit relationship word or unambiguous affiliation. If it does not, delete the
relationship fact and keep only the underlying observed action. Relationship text
must never use `implied`, `significant to`, `seems`, `appears to be` or `suggests`
as a substitute for an explicit edge.

If the prose provides no in-world date, write an undated natural sentence. Never
invent a date or add `On ...` / `As of ...` from missing timestamp metadata. For
repeatable relations, include the distinguishing object in fact_key, for example
`Paz.possession.camera` and `Paz.possession.press_card`; never reuse one generic
fact_key for two different possessions, clues or members.

The response must remain valid JSON when preserving dialogue. Inside JSON string
values, replace dialogue's raw ASCII double quotes with Chinese quotation marks,
or escape them as `\\\"`. Never emit an unescaped `"` inside a JSON string.
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Round 2 coverage-chain writes on grouped interactive-novel session logs."
    )
    parser.add_argument("--env", default=".env")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--rubric-dir", type=Path, default=DEFAULT_RUBRIC_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--add-model", default="gpt-4o-mini")
    parser.add_argument(
        "--write-mode",
        choices=("round2", "interactive_freeform"),
        default="round2",
        help="Use structured Round 2 writes or a novel-aware unconstrained freeform write.",
    )
    parser.add_argument("--traj-ids", default="all", help="Comma-separated UUIDs or 'all'.")
    parser.add_argument("--max-units", type=int, default=None)
    parser.add_argument("--traj-concurrency", type=int, default=4)
    parser.add_argument("--reuse-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conversations = load_interactive_novel_conversations(args.input_dir)
    conversations = _select_conversations(conversations, args.traj_ids)
    rubric_by_traj = _load_previous_rubric(args.rubric_dir)
    args.output_root.mkdir(parents=True, exist_ok=True)
    prompt_dir = args.output_root / "_prompt"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    if args.write_mode == "interactive_freeform":
        (prompt_dir / "freeform_prompt.txt").write_text(
            interactive_novel_freeform_prompt(), encoding="utf-8"
        )
    else:
        (prompt_dir / "coordinated_bucket_prompt.txt").write_text(
            interactive_novel_round2_prompt(), encoding="utf-8"
        )
    _write_json(
        args.output_root / "input_manifest.json",
        {
            "input_dir": str(args.input_dir),
            "scheme": _scheme_name(args.write_mode),
            "add_model": args.add_model,
            "speaker_a": "speakerA",
            "speaker_b": "speakerB",
            "trajectory_count": len(conversations),
            "session_count": sum(len(item.units) for item in conversations),
            "max_units": args.max_units,
            "trajectories": [
                {
                    "trajectory_id": item.conversation_id,
                    "sessions": len(item.units),
                    "previous_rubric": rubric_by_traj.get(item.conversation_id, {}),
                }
                for item in conversations
            ],
        },
    )

    plan = {
        "event": "plan",
        "trajectory_count": len(conversations),
        "session_count": sum(
            min(len(item.units), args.max_units) if args.max_units else len(item.units)
            for item in conversations
        ),
        "concurrency": max(1, args.traj_concurrency),
        "output_root": str(args.output_root),
    }
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    _prepare_env(args.env, args.add_model, concurrency=1, add_bucket_concurrency=1)
    os.environ["V6_BUCKET_TYPES"] = "memory" if args.write_mode == "interactive_freeform" else ",".join(CAPABILITY_BUCKETS)
    os.environ["V6_COORDINATED_ADD"] = "0" if args.write_mode == "interactive_freeform" else "1"
    os.environ["V6_FREEFORM_ADD"] = "1" if args.write_mode == "interactive_freeform" else "0"
    _apply_mode_env("memory_only", topk=30, strip_mcq=False)

    summaries: list[dict[str, Any]] = []
    workers = max(1, min(args.traj_concurrency, len(conversations)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _run_one,
                conversation=conversation,
                env_path=args.env,
                add_model=args.add_model,
                prompt_dir=prompt_dir,
                output_root=args.output_root,
                max_units=args.max_units,
                previous_rubric=rubric_by_traj.get(conversation.conversation_id, {}),
                reuse_completed=args.reuse_completed,
                write_mode=args.write_mode,
            ): conversation.conversation_id
            for conversation in conversations
        }
        for future in as_completed(futures):
            traj_id = futures[future]
            try:
                summary = future.result()
            except Exception as exc:
                summary = {"trajectory_id": traj_id, "status": "failed", "error": str(exc)}
            summaries.append(summary)
            summaries.sort(key=lambda row: str(row.get("trajectory_id", "")))
            _write_json(args.output_root / "summary.json", _aggregate(summaries, conversations, args.write_mode))
            print(json.dumps({"event": "trajectory_done", **summary}, ensure_ascii=False), flush=True)

    aggregate = _aggregate(summaries, conversations, args.write_mode)
    _write_json(args.output_root / "summary.json", aggregate)
    print(json.dumps({"event": "all_done", **aggregate["totals"]}, ensure_ascii=False), flush=True)


def load_interactive_novel_conversations(input_dir: Path) -> list[AdaptedConversation]:
    grouped: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in input_dir.glob("*.json"):
        match = SESSION_FILE_RE.match(path.name)
        if match:
            grouped[match.group("traj")].append((int(match.group("turn")), path))

    conversations: list[AdaptedConversation] = []
    for traj_id, session_files in sorted(grouped.items()):
        units: list[AdaptedUnit] = []
        for session_index, (turn, path) in enumerate(sorted(session_files), start=1):
            payload = json.loads(path.read_text(encoding="utf-8"))
            body = payload.get("request", {}).get("body", {})
            messages: list[AdaptedMessage] = []
            role_counts: Counter[str] = Counter()
            for position, item in enumerate(body.get("messages", []), start=1):
                original_role = str(item.get("role", "")).strip().lower()
                speaker = "speakerA" if original_role == "user" else "speakerB"
                role_counts[speaker] += 1
                suffix = "A" if speaker == "speakerA" else "B"
                message_metadata = {
                    "original_role": original_role,
                    "position": position,
                }
                if item.get("timestamp") not in {None, -1, "-1"}:
                    message_metadata["timestamp"] = item.get("timestamp")
                messages.append(
                    AdaptedMessage(
                        source_id=f"{traj_id}:T{turn:04d}:{suffix}{role_counts[speaker]}",
                        speaker=speaker,
                        text=str(item.get("content", "")),
                        metadata=message_metadata,
                    )
                )
            if not messages:
                continue
            units.append(
                AdaptedUnit(
                    unit_id=f"S{session_index:04d}",
                    unit_type="interactive_novel_session",
                    messages=messages,
                    metadata={
                        "turn": turn,
                        "session_index": session_index,
                        "source_file": path.name,
                        "user_id": body.get("user_id"),
                        "session_id": body.get("session_id"),
                    },
                )
            )
        conversations.append(
            AdaptedConversation(
                conversation_id=traj_id,
                dataset_name="interactive_novel_sft",
                speaker_a="speakerA",
                speaker_b="speakerB",
                units=units,
                questions=[],
                metadata={"input_dir": str(input_dir)},
            )
        )
    return conversations


def interactive_novel_round2_prompt() -> str:
    base = _coordinated_v2_prompt().replace(
        '"kind":"K","status":"M","validity":"V"',
        '"kind":"<matching allowed kind>","status":"<matching allowed status>","validity":"<matching allowed validity>"',
    )
    base = base.replace(
        "- `timeline`: dated/ordered events, actions and outcomes, plans and attempts, and\n"
        "  explicit changes of state, belief, knowledge, location, profile or relationship.",
        "- `timeline`: explicit in-world actions and outcomes, plans, attempts, dated/ordered\n"
        "  events, and real changes of state, belief, knowledge, location, profile or relationship.\n"
        "  Not a static fact merely because it was revealed during the current scene.",
    )
    base = base.replace(
        "- `profile`: stable identity, name, occupation, education, background, durable\n"
        "  ability, home base or long-term goal. Not temporary states or guesses.",
        "- `profile`: stable identity, name, occupation, education, background, durable\n"
        "  ability, home base, long-term goal or durable signature possession. Not temporary\n"
        "  states or guesses.",
    )
    base = base.replace(
        "Use the first matching owner in this order: timeline, list, relationship,\n"
        "preference, profile, evidence.",
        "Choose the owner by semantic form, not by the order of this list and not by the\n"
        "fact's position inside a narrative scene. An informative attributed statement is\n"
        "evidence unless the speech act itself is the event being remembered.",
    )
    marker = "## Goal"
    return base.replace(marker, f"{INTERACTIVE_NOVEL_PROMPT}\n\n{marker}", 1)


def interactive_novel_freeform_prompt() -> str:
    """Supply only the novel role semantics needed by an unconstrained writer."""
    return """This is a memory-writing task for an interactive-fiction conversation. You will receive one session.

speakerA is the player's input, action, choice, or dialogue. speakerB is the narrative/game engine, not a story character. Use speakerB's narration to tell a player attempt from what actually happened. Dialogue quoted inside speakerB's narration belongs to the story character who says it when that is clear.

Write down the memories from this conversation that you think are worth remembering."""


def _scheme_name(write_mode: str) -> str:
    if write_mode == "interactive_freeform":
        return "interactive_novel_contextual_freeform"
    return "refine_v2_coverage_chain_interactive_novel"


def _run_one(
    *,
    conversation: AdaptedConversation,
    env_path: str,
    add_model: str,
    prompt_dir: Path,
    output_root: Path,
    max_units: int | None,
    previous_rubric: dict[str, Any],
    reuse_completed: bool,
    write_mode: str,
) -> dict[str, Any]:
    run_dir = output_root / conversation.conversation_id
    summary_path = run_dir / "summary.json"
    if reuse_completed and summary_path.exists() and (run_dir / "final_store.json").exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["status"] = "reused"
        return summary

    run_dir.mkdir(parents=True, exist_ok=True)
    config = V6Config.from_env(env_path)
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=run_dir,
        search_mode="vector",
    )
    started_at = time.time()
    result = BenchmarkResult(
        timings={
            "started_at": started_at,
            "scheme": _scheme_name(write_mode),
            "dataset": conversation.dataset_name,
            "trajectory_id": conversation.conversation_id,
            "sessions_available": len(conversation.units),
            "max_units": max_units,
            "add_model": add_model,
            "bucket_types": ["memory"] if write_mode == "interactive_freeform" else list(CAPABILITY_BUCKETS),
            "speaker_a": conversation.speaker_a,
            "speaker_b": conversation.speaker_b,
        }
    )
    runner._flush_outputs(run_dir, result)
    store = MemoryStore()
    runner._run_add(
        conversation,
        store,
        clients["add"],
        clients["embedding"],
        result,
        run_dir,
        max_units=max_units,
    )
    result.add_snapshot.append(
        {
            "dataset": conversation.dataset_name,
            "conversation_id": conversation.conversation_id,
            "add_model": add_model,
            "type": "final_store",
            "store": store.to_dict(),
        }
    )
    finished_at = time.time()
    result.timings.update(
        {
            "finished_at": finished_at,
            "elapsed_ms": (finished_at - started_at) * 1000,
            "memory_parents": len(store.memories),
            "memory_children": sum(len(memory.data.content) for memory in store.memories),
        }
    )
    runner._flush_outputs(run_dir, result)
    _write_json(run_dir / "final_store.json", store.to_dict())

    unit_rows = [row for row in result.add_snapshot if row.get("unit_id")]
    errors = [error for row in unit_rows for error in row.get("errors", [])]
    bucket_parents = Counter(memory.data.bucket_type for memory in store.memories)
    bucket_children: Counter[str] = Counter()
    placeholder_tags = 0
    for memory in store.memories:
        bucket_children[memory.data.bucket_type] += len(memory.data.content)
        placeholder_tags += sum(
            "[kind=K]" in child.text
            or "[status=M]" in child.text
            or "[validity=V]" in child.text
            for child in memory.data.content
        )
    summary = {
        "trajectory_id": conversation.conversation_id,
        "status": "completed",
        "sessions": len(unit_rows),
        "sessions_available": len(conversation.units),
        "parents": len(store.memories),
        "children": sum(bucket_children.values()),
        "parents_by_bucket": dict(sorted(bucket_parents.items())),
        "children_by_bucket": dict(sorted(bucket_children.items())),
        "add_error_count": len(errors),
        "add_error_rate": len(errors) / len(unit_rows) if unit_rows else 0.0,
        "placeholder_tag_count": placeholder_tags,
        "elapsed_seconds": finished_at - started_at,
        "previous_writer_rubric": previous_rubric,
        "run_dir": str(run_dir),
    }
    _write_json(summary_path, summary)
    return summary


def _select_conversations(
    conversations: list[AdaptedConversation], raw_ids: str
) -> list[AdaptedConversation]:
    if raw_ids.strip().lower() == "all":
        return conversations
    selected = {item.strip() for item in raw_ids.split(",") if item.strip()}
    known = {item.conversation_id for item in conversations}
    unknown = sorted(selected - known)
    if unknown:
        raise SystemExit(f"unknown trajectory ids: {unknown}")
    return [item for item in conversations if item.conversation_id in selected]


def _load_previous_rubric(rubric_dir: Path) -> dict[str, dict[str, Any]]:
    path = rubric_dir / "turn_scores.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        traj_id = str(row.get("metadata", {}).get("playthrough_id", ""))
        if traj_id:
            grouped[traj_id].append(row)
    result: dict[str, dict[str, Any]] = {}
    for traj_id, items in grouped.items():
        scores = [float(item.get("score", {}).get("quality_score_100", 0)) for item in items]
        result[traj_id] = {
            "source": "previous writer output; context only, not a Round 2 score",
            "turns": len(items),
            "mean_quality_score_100": sum(scores) / len(scores) if scores else None,
            "player_id": items[0].get("metadata", {}).get("player_id"),
        }
    return result


def _aggregate(
    summaries: list[dict[str, Any]], conversations: list[AdaptedConversation], write_mode: str
) -> dict[str, Any]:
    completed = [row for row in summaries if row.get("status") in {"completed", "reused"}]
    total_sessions = sum(int(row.get("sessions", 0)) for row in completed)
    total_errors = sum(int(row.get("add_error_count", 0)) for row in completed)
    return {
        "scheme": _scheme_name(write_mode),
        "runs": sorted(summaries, key=lambda row: str(row.get("trajectory_id", ""))),
        "totals": {
            "trajectories_planned": len(conversations),
            "trajectories_completed": len(completed),
            "sessions_completed": total_sessions,
            "parents": sum(int(row.get("parents", 0)) for row in completed),
            "children": sum(int(row.get("children", 0)) for row in completed),
            "add_error_count": total_errors,
            "add_error_rate": total_errors / total_sessions if total_sessions else 0.0,
            "placeholder_tag_count": sum(
                int(row.get("placeholder_tag_count", 0)) for row in completed
            ),
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
