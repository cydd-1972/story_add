from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.source_adapters import AdaptedConversation, adapter_for_path
from scripts.build_preference_dataset import (
    _extract_prompt_context,
    _parse_writer_response,
    _select_add_attempt,
    _sha256_bytes,
    _sha256_file,
    _write_json,
    _write_jsonl,
)


DATASETS = {
    "locomo": {
        "dataset_id": "locomo_round2_conv3_10",
        "source": PROJECT_ROOT / "test_data" / "locomo_refined.json",
        "run_name": lambda index: f"locomo_conv{index + 1}",
    },
    "halumem": {
        "dataset_id": "halumem_round2_user2_19",
        "source": PROJECT_ROOT / "test_data" / "HaluMem-Medium.jsonl",
        "run_name": lambda index: f"halumem_user{index}",
    },
}
WRITERS = {
    "gpt4o_mini_round2": {
        "model": "gpt-4o-mini",
        "model_dir": "gpt-4o-mini",
    },
    "opus_round2": {
        "model": "claude-opus-4-7",
        "model_dir": "claude-opus-4-7",
    },
}


def _load_attempts(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    trace_path = run_dir / "llm_trace.jsonl"
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") != "add":
            continue
        current_turn = _extract_prompt_context(str(row.get("prompt", ""))).get(
            "current_turn", {}
        )
        unit_id = current_turn.get("unit_id")
        if unit_id:
            grouped.setdefault(str(unit_id), []).append(row)
    return grouped


def _conversation_payload(
    conversation: AdaptedConversation,
    dataset_name: str,
    conversation_index: int,
    run_name: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    sessions: list[dict[str, Any]] = []
    by_unit: dict[str, dict[str, Any]] = {}
    for session_index, unit in enumerate(conversation.units, start=1):
        messages = [
            {
                "source_id": message.source_id,
                "speaker": message.speaker,
                "text": message.text,
                "metadata": message.metadata,
            }
            for message in unit.messages
        ]
        record_id = f"{conversation.conversation_id}:{unit.unit_id}"
        session = {
            "record_id": record_id,
            "session_index": session_index,
            "unit_id": unit.unit_id,
            "unit_type": unit.unit_type,
            "messages": messages,
            "metadata": unit.metadata,
        }
        sessions.append(session)
        by_unit[unit.unit_id] = session
    return (
        {
            "trajectory_id": conversation.conversation_id,
            "dataset_name": dataset_name,
            "conversation_index": conversation_index,
            "run_name": run_name,
            "speaker_a": conversation.speaker_a,
            "speaker_b": conversation.speaker_b,
            "sessions": sessions,
        },
        by_unit,
    )


def _candidate(
    *,
    writer_id: str,
    model: str,
    run_dir: Path,
    session: dict[str, Any],
    attempts: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    selected_row, selected_attempt, attempt_metadata = _select_add_attempt(attempts)
    raw_response = str(selected_row.get("output", ""))
    facts, parse_error, parse_mode = _parse_writer_response(raw_response)
    prompt = str(selected_row.get("prompt", ""))
    context = _extract_prompt_context(prompt)
    current_turn = context.pop("current_turn", None)
    errors: list[str] = []
    if current_turn is None:
        errors.append("missing current_turn in writer prompt")
    else:
        if current_turn.get("unit_id") != session["unit_id"]:
            errors.append(
                f"unit mismatch: {current_turn.get('unit_id')} != {session['unit_id']}"
            )
        actual_sources = [
            message.get("source_id") or message.get("id")
            for message in current_turn.get("messages", [])
        ]
        expected_sources = [message["source_id"] for message in session["messages"]]
        if actual_sources != expected_sources:
            errors.append("current_turn source ids do not match original conversation")
    if selected_row.get("error"):
        errors.append(f"writer API error: {selected_row['error']}")
    if parse_error:
        errors.append(f"writer response parse error: {parse_error}")

    history = context.pop("history_turn", [])
    history_source_ids: list[str] = []
    if isinstance(history, list):
        for unit in history:
            if not isinstance(unit, dict):
                continue
            history_source_ids.extend(
                str(message.get("source_id") or message.get("id"))
                for message in unit.get("messages", [])
                if isinstance(message, dict)
            )

    return (
        {
            "writer_id": writer_id,
            "model": model,
            "scheme": "refine_v2_coverage_chain",
            "raw_response": raw_response,
            "facts": facts,
            "fact_count": len(facts),
            "api_error": selected_row.get("error"),
            "parse_error": parse_error,
            "parse_mode": parse_mode,
            "elapsed_ms": selected_row.get("elapsed_ms"),
            "writer_input": {
                "prompt_sha256": _sha256_bytes(prompt.encode("utf-8")),
                "history_source_ids": history_source_ids,
                "retrieved_memory_by_bucket": context.pop(
                    "retrieved_memory_by_bucket", {}
                ),
                **context,
            },
            "provenance": {
                "run_trace": str(
                    (run_dir / "llm_trace.jsonl").relative_to(PROJECT_ROOT)
                ),
                "attempt_count": len(attempt_metadata),
                "selected_attempt": selected_attempt,
                "attempts": attempt_metadata,
            },
        },
        errors,
    )


def _prepare_output(output_dir: Path, force: bool) -> None:
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        return
    if not force:
        raise FileExistsError(f"{output_dir} exists; pass --force to rebuild")
    for name in (
        "conversations",
        "records",
        "prompts",
        "final_stores",
        "manifest.json",
        "validation_report.json",
    ):
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def build_one(
    *,
    dataset_name: str,
    source_path: Path,
    output_dir: Path,
    run_root: Path,
    prompt_path: Path,
    start_index: int,
    force: bool,
) -> dict[str, Any]:
    _prepare_output(output_dir, force)
    source_sha256 = _sha256_file(source_path)
    conversations = adapter_for_path(source_path).load(source_path)
    selected = list(enumerate(conversations))[start_index:]
    errors: list[dict[str, str]] = []
    fact_counts: Counter[str] = Counter()
    attempt_counts: Counter[str] = Counter()
    repaired_counts: Counter[str] = Counter()
    session_count = 0

    prompt_target_dir = output_dir / "prompts"
    prompt_target_dir.mkdir(parents=True, exist_ok=True)
    for writer_id in WRITERS:
        shutil.copyfile(prompt_path, prompt_target_dir / f"{writer_id}.txt")

    for conversation_index, conversation in selected:
        run_name = DATASETS[dataset_name]["run_name"](conversation_index)
        conversation_payload, sessions_by_unit = _conversation_payload(
            conversation, dataset_name, conversation_index, run_name
        )
        session_count += len(sessions_by_unit)
        _write_json(
            output_dir / "conversations" / f"{conversation.conversation_id}.json",
            conversation_payload,
        )

        attempts_by_writer: dict[str, dict[str, list[dict[str, Any]]]] = {}
        run_dirs: dict[str, Path] = {}
        for writer_id, writer in WRITERS.items():
            run_dir = (
                run_root
                / writer_id
                / dataset_name
                / writer["model_dir"]
                / run_name
            )
            checkpoint = json.loads((run_dir / "checkpoint.json").read_text())
            if checkpoint.get("status") != "completed":
                raise RuntimeError(f"incomplete run: {run_dir}")
            run_dirs[writer_id] = run_dir
            attempts_by_writer[writer_id] = _load_attempts(run_dir)
            if set(attempts_by_writer[writer_id]) != set(sessions_by_unit):
                errors.append(
                    {
                        "record_id": conversation.conversation_id,
                        "writer_id": writer_id,
                        "error": "writer unit ids differ from source conversation",
                    }
                )

        records: list[dict[str, Any]] = []
        for unit_id, session in sessions_by_unit.items():
            candidates: dict[str, Any] = {}
            for writer_id, writer in WRITERS.items():
                attempts = attempts_by_writer[writer_id].get(unit_id, [])
                if not attempts:
                    errors.append(
                        {
                            "record_id": session["record_id"],
                            "writer_id": writer_id,
                            "error": "missing writer attempt",
                        }
                    )
                    continue
                candidate, candidate_errors = _candidate(
                    writer_id=writer_id,
                    model=writer["model"],
                    run_dir=run_dirs[writer_id],
                    session=session,
                    attempts=attempts,
                )
                candidates[writer_id] = candidate
                fact_counts[writer_id] += candidate["fact_count"]
                attempt_counts[writer_id] += candidate["provenance"]["attempt_count"]
                repaired_counts[writer_id] += candidate["parse_mode"] != "strict"
                for error in candidate_errors:
                    errors.append(
                        {
                            "record_id": session["record_id"],
                            "writer_id": writer_id,
                            "error": error,
                        }
                    )
            records.append(
                {
                    "record_id": session["record_id"],
                    "trajectory_id": conversation.conversation_id,
                    "turn_index": session["session_index"],
                    "session_index": session["session_index"],
                    "unit_id": unit_id,
                    "conversation_ref": {
                        "file": f"conversations/{conversation.conversation_id}.json",
                        "record_id": session["record_id"],
                    },
                    "writer_candidates": candidates,
                    "preference": {
                        "status": "unlabeled",
                        "chosen": None,
                        "rejected": None,
                        "dimensions": {},
                        "annotator": None,
                        "notes": None,
                    },
                }
            )
        _write_jsonl(
            output_dir / "records" / f"{conversation.conversation_id}.jsonl",
            records,
        )
        for writer_id, run_dir in run_dirs.items():
            target = (
                output_dir
                / "final_stores"
                / writer_id
                / f"{conversation.conversation_id}.json"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run_dir / "final_store.json", target)

    labels_path = output_dir / "labels" / "preference_labels.jsonl"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    if not labels_path.exists():
        labels_path.write_text("", encoding="utf-8")

    manifest = {
        "dataset_id": DATASETS[dataset_name]["dataset_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "candidate_archive_unlabeled",
        "dataset": dataset_name,
        "excluded_conversation_indices": list(range(start_index)),
        "source": {
            "file": str(source_path.relative_to(PROJECT_ROOT)),
            "sha256": source_sha256,
        },
        "counts": {
            "trajectories": len(selected),
            "sessions": session_count,
            "candidates": {
                writer_id: session_count for writer_id in WRITERS
            },
            "parsed_facts": dict(fact_counts),
            "writer_attempts": dict(attempt_counts),
            "delimiter_repaired_candidates": dict(repaired_counts),
            "validation_errors": len(errors),
        },
        "writers": {
            writer_id: {
                "model": writer["model"],
                "prompt_file": f"prompts/{writer_id}.txt",
                "prompt_sha256": _sha256_file(
                    output_dir / "prompts" / f"{writer_id}.txt"
                ),
            }
            for writer_id, writer in WRITERS.items()
        },
        "trajectories": [
            {
                "conversation_index": index,
                "conversation_id": conversation.conversation_id,
                "run_name": DATASETS[dataset_name]["run_name"](index),
                "sessions": len(conversation.units),
            }
            for index, conversation in selected
        ],
    }
    validation = {
        "valid": not errors,
        "checks": {
            "all_runs_complete": True,
            "all_writer_responses_parse": not any(
                "parse error" in item["error"] for item in errors
            ),
            "all_current_turns_align": not any(
                "mismatch" in item["error"] or "unit ids differ" in item["error"]
                for item in errors
            ),
            "all_api_calls_succeeded": not any(
                "API error" in item["error"] for item in errors
            ),
        },
        "errors": errors,
    }
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "validation_report.json", validation)
    return {"manifest": manifest, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build repo-resident LoCoMo/HaluMem Round 2 preference pairs."
    )
    parser.add_argument("--run-root", type=Path, default=Path("outputs/preference_round2_remaining"))
    parser.add_argument("--dataset", choices=tuple(DATASETS) + ("all",), default="all")
    parser.add_argument("--start-index", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    prompt_path = (
        run_root
        / "_prompt_variants"
        / "refine_v2_coverage_chain"
        / "coordinated_bucket_prompt.txt"
    )
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    results: dict[str, Any] = {}
    for dataset_name in selected:
        spec = DATASETS[dataset_name]
        results[dataset_name] = build_one(
            dataset_name=dataset_name,
            source_path=Path(spec["source"]),
            output_dir=(
                PROJECT_ROOT
                / "preference_optimization"
                / "datasets"
                / spec["dataset_id"]
            ),
            run_root=run_root,
            prompt_path=prompt_path,
            start_index=args.start_index,
            force=args.force,
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if not all(result["validation"]["valid"] for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
