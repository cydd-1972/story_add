from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


TRACE_RE = re.compile(r"trace(\d+)_final\.json$", re.IGNORECASE)
MCQ_OPTION_RE = re.compile(r"^[A-Fa-f][\.．、\)]\s*")
MCQ_HINT_RE = re.compile(r"(唯一正确选项|\(X\)|（X）)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert story traces into a LoCoMo-compatible natural-language QA dataset."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("trace_qa_new"))
    parser.add_argument(
        "--consistency-qa",
        type=Path,
        default=Path("trace_qa_new/consistency_memory_50qa.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("trace_qa_new/refined/locomo_refined.json"),
    )
    return parser.parse_args()


def strip_mcq(question: str) -> str:
    kept: list[str] = []
    for line in question.splitlines():
        stripped = line.strip()
        if MCQ_OPTION_RE.match(stripped) or MCQ_HINT_RE.search(stripped):
            continue
        if stripped:
            kept.append(stripped)
    return "\n".join(kept).strip()


def load_single_row(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else [payload]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"{path} must contain exactly one conversation row")
    return rows[0]


def split_sessions(conversation: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    source_session_keys = sorted(
        (
            key
            for key, value in conversation.items()
            if key.startswith("session_")
            and not key.endswith("_date_time")
            and isinstance(value, list)
        ),
        key=lambda key: int("".join(ch for ch in key if ch.isdigit()) or "0"),
    )
    for key in source_session_keys:
        messages.extend(conversation[key])

    if not messages or str(messages[0].get("speaker", "")).lower() != "assistant":
        raise ValueError("story trace must begin with one assistant message")

    chunks = [[messages[0]]]
    for index in range(1, len(messages), 2):
        chunk = messages[index : index + 2]
        if [str(item.get("speaker", "")).lower() for item in chunk] != ["user", "assistant"]:
            raise ValueError(f"invalid user/assistant pair at source message offset {index}")
        chunks.append(chunk)

    source_date = conversation.get("session_1_date_time") or conversation.get("date_time")
    refined: dict[str, Any] = {
        "speaker_a": "user",
        "speaker_b": "assistant",
    }
    for session_index, chunk in enumerate(chunks, start=1):
        refined[f"session_{session_index}_date_time"] = source_date
        refined[f"session_{session_index}"] = [
            {
                "speaker": str(item.get("speaker", "")),
                "dia_id": str(item.get("dia_id") or f"D1:{position}"),
                "text": str(item.get("text") or item.get("content") or ""),
                **{
                    key: value
                    for key, value in item.items()
                    if key not in {"speaker", "dia_id", "text", "content"}
                },
            }
            for position, item in enumerate(chunk, start=1)
        ]
    return refined


def convert_original_question(item: dict[str, Any], trace_id: int) -> dict[str, Any]:
    answer_text = str(item.get("answer_text") or "").strip()
    if not answer_text:
        answer = item.get("answer")
        if isinstance(answer, list):
            answer_text = str(answer[0]).strip() if answer else ""
        else:
            answer_text = str(answer or "").strip()
    if not answer_text:
        raise ValueError(f"trace {trace_id} question has no natural-language answer: {item!r}")

    qa_id = str(item.get("qa_id") or "").strip()
    return {
        "qa_id": qa_id,
        "question": strip_mcq(str(item.get("question") or "")),
        "answer": [answer_text],
        "evidence": [str(value) for value in item.get("evidence", [])],
        "category": item.get("category"),
        "label": item.get("label"),
        "character": item.get("character"),
        "reasoning_steps": item.get("reasoning_steps", []),
        "evidence_dialogues": item.get("evidence_dialogues", []),
        "qa_source": "trace_qa_new",
        "source_format": "natural_language_qa",
    }


def load_consistency_questions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError(f"{path} does not contain an items list")

    questions = []
    for position, item in enumerate(items, start=1):
        question = str(item.get("question") or "").strip()
        answer = str(
            item.get("reference_answer") or item.get("answer") or item.get("answer_text") or ""
        ).strip()
        if not question or not answer:
            raise ValueError(f"consistency item {position} lacks question or answer")
        item_id = item.get("id", position)
        questions.append(
            {
                "qa_id": f"story_trace6_consistency_{int(item_id):03d}",
                "question": question,
                "answer": [answer],
                "evidence": [],
                "category": item.get("category", "consistency"),
                "label": "Consistency Memory",
                "qa_source": "consistency_memory_50qa",
                "source_format": "natural_language_qa",
            }
        )
    return questions


def build_dataset(input_dir: Path, consistency_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    traces: list[tuple[int, Path]] = []
    for path in input_dir.glob("trace*_final.json"):
        match = TRACE_RE.match(path.name)
        if match:
            traces.append((int(match.group(1)), path))
    traces.sort()
    if not traces:
        raise ValueError(f"no trace*_final.json files found under {input_dir}")

    consistency = load_consistency_questions(consistency_path)
    dataset: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    all_qa_ids: set[str] = set()

    for trace_id, path in traces:
        row = load_single_row(path)
        conversation = split_sessions(row.get("conversation") or {})
        questions = [convert_original_question(item, trace_id) for item in row.get("qa", [])]
        original_question_count = len(questions)
        if trace_id == 6:
            questions.extend(consistency)

        for question in questions:
            qa_id = question["qa_id"]
            if not qa_id or qa_id in all_qa_ids:
                raise ValueError(f"missing or duplicate qa_id: {qa_id!r}")
            all_qa_ids.add(qa_id)
            if not question["question"] or not question["answer"][0]:
                raise ValueError(f"empty question or answer: {qa_id}")
            if MCQ_OPTION_RE.search(question["question"]) or MCQ_HINT_RE.search(question["question"]):
                raise ValueError(f"MCQ content remained in refined question: {qa_id}")

        session_count = len([key for key in conversation if re.fullmatch(r"session_\d+", key)])
        message_count = sum(
            len(value)
            for key, value in conversation.items()
            if re.fullmatch(r"session_\d+", key) and isinstance(value, list)
        )
        dataset.append(
            {
                "sample_id": f"story_trace{trace_id}",
                "dataset": "story_qa_refined",
                "conversation": conversation,
                "qa": questions,
                "metadata": {
                    "trace_id": trace_id,
                    "source_file": str(path),
                    "sessionization": "first assistant; then each user+assistant pair",
                },
            }
        )
        report_rows.append(
            {
                "sample_id": f"story_trace{trace_id}",
                "sessions": session_count,
                "messages": message_count,
                "original_qa": original_question_count,
                "consistency_qa": len(consistency) if trace_id == 6 else 0,
                "total_qa": len(questions),
            }
        )

    report = {
        "format": "LoCoMo-compatible",
        "dataset": "story_qa_refined",
        "conversations": len(dataset),
        "total_qa": sum(item["total_qa"] for item in report_rows),
        "consistency_source": str(consistency_path),
        "traces": report_rows,
    }
    return dataset, report


def main() -> None:
    args = parse_args()
    dataset, report = build_dataset(args.input_dir, args.consistency_qa)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = args.output.with_name("conversion_report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), **report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
