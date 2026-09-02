from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "outputs" / "sft_round2_516_input"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "preference_optimization" / "datasets" / "novel_round2_516"
)
DEFAULT_RUNS = {
    "gpt4o_mini_round2": PROJECT_ROOT / "outputs" / "sft_round2_516_gpt4omini",
    "opus_round2": PROJECT_ROOT / "outputs" / "sft_round2_516_claude_opus",
}
SESSION_FILE_RE = re.compile(r"^(?P<traj>.+)\.turn-(?P<turn>\d+)\.json$")
JSON_TAG_RE = re.compile(r"<(?P<tag>[a-z_]+)>\s*(?P<body>.*?)\s*</(?P=tag)>", re.DOTALL)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _repair_json_delimiters(text: str) -> str:
    """Mirror the writer pipeline's conservative JSON delimiter repair."""
    output: list[str] = []
    stack: list[str] = []
    closing = {"{": "}", "[": "]"}
    opening_for = {"}": "{", "]": "["}
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                output.append(char)
                escaped = False
            elif char == "\\":
                output.append(char)
                escaped = True
            elif char == '"':
                next_char = text[index + 1] if index + 1 < len(text) else ""
                quote_is_internal = bool(
                    next_char
                    and not next_char.isspace()
                    and next_char not in ",:}]"
                )
                if next_char == ",":
                    after_comma = text[index + 2 :].lstrip()
                    quote_is_internal = bool(
                        after_comma and after_comma[0] not in '"{}[]'
                    )
                if quote_is_internal:
                    output.append('\\"')
                else:
                    output.append(char)
                    in_string = False
            else:
                output.append(char)
            continue
        if char == '"':
            in_string = True
            output.append(char)
        elif char in closing:
            stack.append(char)
            output.append(char)
        elif char in opening_for:
            while stack and stack[-1] != opening_for[char]:
                output.append(closing[stack.pop()])
            if stack:
                stack.pop()
                output.append(char)
        else:
            output.append(char)
    while stack:
        output.append(closing[stack.pop()])
    return "".join(output)


def _parse_writer_response(
    raw: str,
) -> tuple[list[dict[str, Any]], str | None, str]:
    candidate = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        payload = json.loads(candidate)
        parse_mode = "strict"
    except json.JSONDecodeError:
        repaired = _repair_json_delimiters(candidate)
        try:
            payload = json.loads(repaired)
            parse_mode = "delimiter_repair"
        except json.JSONDecodeError:
            try:
                payload, _ = json.JSONDecoder().raw_decode(repaired.lstrip())
                parse_mode = "delimiter_repair_prefix"
            except json.JSONDecodeError as exc:
                return (
                    [],
                    f"{exc.msg} at line {exc.lineno}, column {exc.colno}",
                    "failed",
                )
    if not isinstance(payload, dict) or not isinstance(payload.get("facts"), list):
        return [], "response is not an object containing a facts list", parse_mode
    if not all(isinstance(fact, dict) for fact in payload["facts"]):
        return [], "facts contains a non-object item", parse_mode
    return payload["facts"], None, parse_mode


def _extract_prompt_context(prompt: str) -> dict[str, Any]:
    tagged: dict[str, Any] = {}
    for match in JSON_TAG_RE.finditer(prompt):
        tag = match.group("tag")
        if tag not in {"retrieved_memory_by_bucket", "history_turn", "current_turn"}:
            continue
        try:
            tagged[tag] = json.loads(match.group("body"))
        except json.JSONDecodeError as exc:
            tagged[f"{tag}_parse_error"] = str(exc)
    return tagged


def _source_origin(path: Path) -> str:
    resolved = path.resolve()
    return resolved.parent.name


def _load_conversations(input_dir: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in input_dir.glob("*.json"):
        match = SESSION_FILE_RE.match(path.name)
        if match:
            grouped[match.group("traj")].append((int(match.group("turn")), path))

    conversations: dict[str, list[dict[str, Any]]] = {}
    for trajectory_id, items in sorted(grouped.items()):
        sessions: list[dict[str, Any]] = []
        for session_index, (turn, path) in enumerate(sorted(items), start=1):
            payload = json.loads(path.read_text(encoding="utf-8"))
            body = payload.get("request", {}).get("body", {})
            role_counts: Counter[str] = Counter()
            messages: list[dict[str, Any]] = []
            for position, item in enumerate(body.get("messages", []), start=1):
                original_role = str(item.get("role", "")).strip().lower()
                speaker = "speakerA" if original_role == "user" else "speakerB"
                role_counts[speaker] += 1
                suffix = "A" if speaker == "speakerA" else "B"
                source_id = (
                    f"{trajectory_id}:T{turn:04d}:{suffix}{role_counts[speaker]}"
                )
                message = {
                    "source_id": source_id,
                    "speaker": speaker,
                    "original_role": original_role,
                    "position": position,
                    "text": str(item.get("content", "")),
                }
                if item.get("timestamp") not in {None, -1, "-1"}:
                    message["timestamp"] = item.get("timestamp")
                messages.append(message)
            if not messages:
                raise ValueError(f"No messages in {path}")
            raw_bytes = path.read_bytes()
            sessions.append(
                {
                    "record_id": f"{trajectory_id}:T{turn:04d}",
                    "turn_index": turn,
                    "session_index": session_index,
                    "unit_id": f"S{session_index:04d}",
                    "unit_type": "interactive_novel_session",
                    "messages": messages,
                    "metadata": {
                        "source_file": path.name,
                        "source_origin": _source_origin(path),
                        "source_sha256": _sha256_bytes(raw_bytes),
                        "user_id": body.get("user_id"),
                        "session_id": body.get("session_id"),
                    },
                }
            )
        conversations[trajectory_id] = sessions
    return conversations


def _load_add_rows(
    run_root: Path, trajectory_id: str
) -> dict[str, list[dict[str, Any]]]:
    trace_path = run_root / trajectory_id / "llm_trace.jsonl"
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("stage") != "add":
            continue
        current_turn = _extract_prompt_context(str(row.get("prompt", ""))).get(
            "current_turn", {}
        )
        unit_id = current_turn.get("unit_id")
        if unit_id:
            grouped[str(unit_id)].append(row)
        else:
            grouped["__missing_unit_id__"].append(row)
    return dict(grouped)


def _select_add_attempt(
    attempts: list[dict[str, Any]],
) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    attempt_metadata: list[dict[str, Any]] = []
    selected_index: int | None = None
    for index, attempt in enumerate(attempts, start=1):
        raw_response = str(attempt.get("output", ""))
        _, parse_error, parse_mode = _parse_writer_response(raw_response)
        successful = not attempt.get("error") and parse_error is None
        if successful:
            selected_index = index
        attempt_metadata.append(
            {
                "attempt_index": index,
                "selected": False,
                "api_error": attempt.get("error"),
                "parse_error": parse_error,
                "parse_mode": parse_mode,
                "elapsed_ms": attempt.get("elapsed_ms"),
                "raw_response": raw_response,
                "raw_response_sha256": _sha256_bytes(raw_response.encode("utf-8")),
            }
        )
    if selected_index is None:
        selected_index = len(attempts)
    attempt_metadata[selected_index - 1]["selected"] = True
    # The selected raw response already lives at candidate.raw_response.
    # Keep only a reference here so the archive does not dump it twice.
    attempt_metadata[selected_index - 1].pop("raw_response", None)
    attempt_metadata[selected_index - 1]["raw_response_ref"] = "candidate.raw_response"
    return attempts[selected_index - 1], selected_index, attempt_metadata


def _candidate_record(
    *,
    writer_id: str,
    run_root: Path,
    trajectory_id: str,
    session: dict[str, Any],
    add_row: dict[str, Any],
    selected_attempt: int,
    attempts: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    raw_response = str(add_row.get("output", ""))
    facts, parse_error, parse_mode = _parse_writer_response(raw_response)
    prompt = str(add_row.get("prompt", ""))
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
        current_sources = [
            message.get("source_id") or message.get("id")
            for message in current_turn.get("messages", [])
        ]
        expected_sources = [message["source_id"] for message in session["messages"]]
        if current_sources != expected_sources:
            errors.append("current_turn source ids do not match original conversation")
    if add_row.get("error"):
        errors.append(f"writer API error: {add_row['error']}")
    if parse_error:
        errors.append(f"writer response parse error: {parse_error}")

    history = context.pop("history_turn", [])
    history_source_ids: list[str] = []
    if isinstance(history, list):
        for unit in history:
            if isinstance(unit, dict):
                history_source_ids.extend(
                    str(message.get("source_id") or message.get("id"))
                    for message in unit.get("messages", [])
                    if isinstance(message, dict)
                )

    candidate = {
        "writer_id": writer_id,
        "model": add_row.get("model"),
        "scheme": "refine_v2_coverage_chain_interactive_novel",
        "raw_response": raw_response,
        "facts": facts,
        "fact_count": len(facts),
        "api_error": add_row.get("error"),
        "parse_error": parse_error,
        "parse_mode": parse_mode,
        "elapsed_ms": add_row.get("elapsed_ms"),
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
                (run_root / trajectory_id / "llm_trace.jsonl").relative_to(PROJECT_ROOT)
            ),
            "attempt_count": len(attempts),
            "selected_attempt": selected_attempt,
            "attempts": attempts,
        },
    }
    return candidate, errors


def build_dataset(
    *,
    input_dir: Path,
    output_dir: Path,
    runs: dict[str, Path],
    force: bool,
) -> dict[str, Any]:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"{output_dir} exists; pass --force to rebuild")
        # Keep hand-written dataset documentation while replacing generated artifacts.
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

    conversations = _load_conversations(input_dir)
    all_errors: list[dict[str, str]] = []
    fact_totals: Counter[str] = Counter()
    attempt_totals: Counter[str] = Counter()
    retry_totals: Counter[str] = Counter()
    discarded_failure_totals: Counter[str] = Counter()
    model_names: dict[str, set[str]] = defaultdict(set)
    record_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for trajectory_id, sessions in sorted(conversations.items()):
        additions = {
            writer_id: _load_add_rows(run_root, trajectory_id)
            for writer_id, run_root in runs.items()
        }
        expected_unit_ids = {session["unit_id"] for session in sessions}
        for writer_id, rows_by_unit in additions.items():
            actual_unit_ids = set(rows_by_unit) - {"__missing_unit_id__"}
            if actual_unit_ids != expected_unit_ids:
                all_errors.append(
                    {
                        "record_id": trajectory_id,
                        "writer_id": writer_id,
                        "error": (
                            f"unit ids differ; missing={sorted(expected_unit_ids - actual_unit_ids)}, "
                            f"unexpected={sorted(actual_unit_ids - expected_unit_ids)}"
                        ),
                    }
                )

        for session in sessions:
            candidates: dict[str, Any] = {}
            for writer_id, run_root in runs.items():
                attempts_for_unit = additions[writer_id].get(session["unit_id"], [])
                if not attempts_for_unit:
                    continue
                add_row, selected_attempt, attempt_metadata = _select_add_attempt(
                    attempts_for_unit
                )
                candidate, errors = _candidate_record(
                    writer_id=writer_id,
                    run_root=run_root,
                    trajectory_id=trajectory_id,
                    session=session,
                    add_row=add_row,
                    selected_attempt=selected_attempt,
                    attempts=attempt_metadata,
                )
                candidates[writer_id] = candidate
                fact_totals[writer_id] += candidate["fact_count"]
                attempt_totals[writer_id] += len(attempt_metadata)
                retry_totals[writer_id] += max(0, len(attempt_metadata) - 1)
                discarded_failure_totals[writer_id] += sum(
                    1
                    for attempt in attempt_metadata
                    if not attempt["selected"]
                    and (attempt["api_error"] or attempt["parse_error"])
                )
                model_names[writer_id].add(str(candidate["model"]))
                for error in errors:
                    all_errors.append(
                        {
                            "record_id": session["record_id"],
                            "writer_id": writer_id,
                            "error": error,
                        }
                    )

            record_rows[trajectory_id].append(
                {
                    "record_id": session["record_id"],
                    "trajectory_id": trajectory_id,
                    "turn_index": session["turn_index"],
                    "session_index": session["session_index"],
                    "unit_id": session["unit_id"],
                    "conversation_ref": {
                        "file": f"conversations/{trajectory_id}.json",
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

    # Write only after the complete source alignment check has run.
    output_dir.mkdir(parents=True, exist_ok=True)
    for trajectory_id, sessions in sorted(conversations.items()):
        _write_json(
            output_dir / "conversations" / f"{trajectory_id}.json",
            {
                "trajectory_id": trajectory_id,
                "dataset_name": "interactive_novel_sft",
                "speaker_semantics": {
                    "speakerA": "player-side input, action or dialogue",
                    "speakerB": "interactive-fiction narrative engine",
                },
                "sessions": sessions,
            },
        )
        _write_jsonl(
            output_dir / "records" / f"{trajectory_id}.jsonl",
            record_rows[trajectory_id],
        )

    for writer_id, run_root in runs.items():
        prompt = run_root / "_prompt" / "coordinated_bucket_prompt.txt"
        prompt_target = output_dir / "prompts" / f"{writer_id}.txt"
        prompt_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prompt, prompt_target)
        for trajectory_id in conversations:
            source = run_root / trajectory_id / "final_store.json"
            target = output_dir / "final_stores" / writer_id / f"{trajectory_id}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    labels_path = output_dir / "labels" / "preference_labels.jsonl"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    if not labels_path.exists():
        labels_path.write_text("", encoding="utf-8")

    source_roots = sorted(
        {
            str(path.resolve().parent)
            for path in input_dir.glob("*.json")
            if SESSION_FILE_RE.match(path.name)
        }
    )
    manifest = {
        "dataset_id": "novel_round2_516",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "candidate_archive_unlabeled",
        "description": (
            "Interactive-novel sessions paired with neutral GPT-4o-mini and Claude "
            "Opus Round 2 memory-write candidates."
        ),
        "counts": {
            "trajectories": len(conversations),
            "sessions": sum(len(sessions) for sessions in conversations.values()),
            "candidates": {
                writer_id: sum(len(rows) for rows in record_rows.values())
                for writer_id in runs
            },
            "parsed_facts": dict(sorted(fact_totals.items())),
            "writer_attempts": dict(sorted(attempt_totals.items())),
            "retry_attempts": dict(sorted(retry_totals.items())),
            "discarded_attempts": {
                writer_id: attempt_totals[writer_id]
                - sum(len(rows) for rows in record_rows.values())
                for writer_id in runs
            },
            "discarded_failed_attempts": dict(
                sorted(discarded_failure_totals.items())
            ),
            "validation_errors": len(all_errors),
        },
        "writers": {
            writer_id: {
                "models": sorted(model_names[writer_id]),
                "run_root": str(run_root.relative_to(PROJECT_ROOT)),
                "prompt_file": f"prompts/{writer_id}.txt",
                "prompt_sha256": _sha256_file(
                    output_dir / "prompts" / f"{writer_id}.txt"
                ),
            }
            for writer_id, run_root in runs.items()
        },
        "source": {
            "input_index": str(input_dir.relative_to(PROJECT_ROOT)),
            "resolved_source_roots": source_roots,
            "excluded_field": (
                "The source JSON response field belongs to an older external memory "
                "service and is intentionally excluded."
            ),
        },
        "trajectory_counts": {
            trajectory_id: len(sessions)
            for trajectory_id, sessions in sorted(conversations.items())
        },
        "format": {
            "conversations": "conversations/<trajectory_id>.json",
            "paired_candidates": "records/<trajectory_id>.jsonl",
            "materialized_stores": "final_stores/<writer_id>/<trajectory_id>.json",
            "labels": "labels/preference_labels.jsonl",
        },
    }
    _write_json(output_dir / "manifest.json", manifest)
    validation = {
        "valid": not all_errors,
        "checks": {
            "trajectory_count": len(conversations),
            "session_count": sum(len(value) for value in conversations.values()),
            "candidate_count_by_writer": manifest["counts"]["candidates"],
            "all_writer_responses_parse": not any(
                "parse error" in row["error"] for row in all_errors
            ),
            "all_current_turns_align": not any(
                "mismatch" in row["error"] or "missing current_turn" in row["error"]
                for row in all_errors
            ),
            "all_api_calls_succeeded": not any(
                "API error" in row["error"] for row in all_errors
            ),
        },
        "errors": all_errors,
    }
    _write_json(output_dir / "validation_report.json", validation)
    return {"manifest": manifest, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a neutral preference-candidate archive from completed writer runs."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gpt4o-run", type=Path, default=DEFAULT_RUNS["gpt4o_mini_round2"])
    parser.add_argument("--opus-run", type=Path, default=DEFAULT_RUNS["opus_round2"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_dataset(
        input_dir=args.input_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        runs={
            "gpt4o_mini_round2": args.gpt4o_run.resolve(),
            "opus_round2": args.opus_run.resolve(),
        },
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["validation"]["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
