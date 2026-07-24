from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .adapter import load_readable_turns


@dataclass(slots=True)
class AdaptedMessage:
    source_id: str
    speaker: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.source_id,
            "source_id": self.source_id,
            "speaker": self.speaker,
            "text": self.text,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class AdaptedUnit:
    unit_id: str
    unit_type: str
    messages: list[AdaptedMessage]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_type": self.unit_type,
            "messages": [message.to_dict() for message in self.messages],
            "metadata": self.metadata,
        }

    def current_messages(self) -> list[AdaptedMessage]:
        return self.messages

    @property
    def query_text(self) -> str:
        return "\n".join(message.text for message in self.messages if message.text)


@dataclass(slots=True)
class AdaptedQuestion:
    question: str
    gold_answers: list[str]
    evidence: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AdaptedConversation:
    conversation_id: str
    dataset_name: str
    speaker_a: str
    speaker_b: str
    units: list[AdaptedUnit]
    questions: list[AdaptedQuestion]
    metadata: dict[str, Any] = field(default_factory=dict)


class SourceAdapter(Protocol):
    dataset_name: str

    def load(self, path: str | Path, max_conversations: int | None = None) -> list[AdaptedConversation]:
        ...


class NovelTurnAdapter:
    dataset_name = "novel"

    def load(self, path: str | Path, max_conversations: int | None = None) -> list[AdaptedConversation]:
        turns = load_readable_turns(path)
        units = [
            AdaptedUnit(
                unit_id=f"turn_{turn.turn}",
                unit_type="turn",
                messages=[
                    AdaptedMessage(source_id=turn.user_id, speaker="user", text=turn.user_input),
                    AdaptedMessage(source_id=turn.narrative_id, speaker="narrative", text=turn.narrative_text),
                ],
                metadata={"turn": turn.turn},
            )
            for turn in turns
        ]
        return [
            AdaptedConversation(
                conversation_id=Path(path).stem,
                dataset_name=self.dataset_name,
                speaker_a="user",
                speaker_b="narrative",
                units=units,
                questions=[],
            )
        ][:max_conversations]


class LocomoAdapter:
    dataset_name = "locomo_refined"

    def load(self, path: str | Path, max_conversations: int | None = None) -> list[AdaptedConversation]:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        conversations = []
        for index, row in enumerate(rows[:max_conversations]):
            conv = row["conversation"]
            units = []
            session_indices = sorted(
                int(key.split("_")[1])
                for key in conv
                if key.startswith("session_") and key[8:].isdigit()
            )
            for session_index in session_indices:
                key = f"session_{session_index}"
                if not conv.get(key):
                    continue
                messages = [
                    AdaptedMessage(
                        source_id=str(item.get("dia_id") or f"D{session_index}:{position + 1}"),
                        speaker=str(item.get("speaker", "")),
                        text=str(item.get("text", "")),
                        metadata={k: v for k, v in item.items() if k not in {"speaker", "dia_id", "text"}},
                    )
                    for position, item in enumerate(conv[key])
                ]
                units.append(
                    AdaptedUnit(
                        unit_id=f"D{session_index}",
                        unit_type="session",
                        messages=messages,
                        metadata={"date_time": conv.get(f"session_{session_index}_date_time")},
                    )
                )
            questions = [
                AdaptedQuestion(
                    question=str(item["question"]),
                    gold_answers=[str(answer) for answer in item.get("answer", [])],
                    evidence=[str(evidence) for evidence in item.get("evidence", [])],
                    metadata={k: v for k, v in item.items() if k not in {"question", "answer", "evidence"}},
                )
                for item in row.get("qa", [])
            ]
            conversations.append(
                AdaptedConversation(
                    conversation_id=str(row.get("sample_id", f"locomo_{index}")),
                    dataset_name=self.dataset_name,
                    speaker_a=str(conv.get("speaker_a", "speaker_a")),
                    speaker_b=str(conv.get("speaker_b", "speaker_b")),
                    units=units,
                    questions=questions,
                    metadata={"sample_id": row.get("sample_id")},
                )
            )
        return conversations


class HaluMemAdapter:
    dataset_name = "HaluMem-Medium"

    def load(self, path: str | Path, max_conversations: int | None = None) -> list[AdaptedConversation]:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        conversations = []
        selected = lines if max_conversations is None else lines[:max_conversations]
        for index, line in enumerate(selected):
            row = json.loads(line)
            units = []
            for session_index, session in enumerate(row.get("sessions", []), start=1):
                messages = []
                # Use per-message position so user/assistant that share dialogue_turn stay unique.
                for position, item in enumerate(session.get("dialogue", []), start=1):
                    role = str(item.get("role", ""))
                    source_id = f"D{session_index}:{position}"
                    messages.append(
                        AdaptedMessage(
                            source_id=source_id,
                            speaker=role,
                            text=str(item.get("content", "")),
                            metadata={
                                k: v
                                for k, v in item.items()
                                if k not in {"role", "content"}
                            }
                            | {"dialogue_turn": item.get("dialogue_turn")},
                        )
                    )
                units.append(
                    AdaptedUnit(
                        unit_id=f"S{session_index}",
                        unit_type="session",
                        messages=messages,
                        metadata={
                            "date_time": session.get("start_time"),
                            "start_time": session.get("start_time"),
                            "end_time": session.get("end_time"),
                            # Gold-ish annotations kept for analysis only; not fed into Add prompts.
                            "memory_points": session.get("memory_points", []),
                        },
                    )
                )
            questions = []
            for session_index, session in enumerate(row.get("sessions", []), start=1):
                for item in session.get("questions", []):
                    question = item.get("question") or item.get("query")
                    if not question:
                        continue
                    answer = item.get("answer") or item.get("gold_answer") or item.get("target") or []
                    if isinstance(answer, str):
                        answer = [answer]
                    questions.append(
                        AdaptedQuestion(
                            question=str(question),
                            gold_answers=[str(value) for value in answer],
                            evidence=[str(value) for value in item.get("evidence", [])],
                            metadata={
                                "session_id": f"S{session_index}",
                                **{
                                    k: v
                                    for k, v in item.items()
                                    if k
                                    not in {
                                        "question",
                                        "query",
                                        "answer",
                                        "gold_answer",
                                        "target",
                                        "evidence",
                                    }
                                },
                            },
                        )
                    )
            conversations.append(
                AdaptedConversation(
                    conversation_id=str(row.get("uuid", f"halumem_{index}")),
                    dataset_name=self.dataset_name,
                    speaker_a="user",
                    speaker_b="assistant",
                    units=units,
                    questions=questions,
                    # persona_info is dataset-side profile; not injected into Add (avoids Boundary leakage).
                    metadata={"persona_info": row.get("persona_info"), "line_index": index},
                )
            )
        return conversations


class StoryQAAdapter:
    dataset_name = "story_qa"

    def load(self, path: str | Path, max_conversations: int | None = None) -> list[AdaptedConversation]:
        path = Path(path)
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = [rows]
        conversations: list[AdaptedConversation] = []
        for index, row in enumerate(rows[:max_conversations]):
            conversations.append(self._adapt_row(path, row, index))
        return conversations

    def _adapt_row(self, path: Path, row: dict[str, Any], index: int) -> AdaptedConversation:
        conversation = row.get("conversation") or {}
        flat_messages = _flatten_story_messages(conversation)
        units = _story_units_from_messages(flat_messages, conversation)
        questions = [
            AdaptedQuestion(
                question=str(item["question"]),
                gold_answers=_story_gold_answers(item),
                evidence=[str(value) for value in item.get("evidence", [])],
                metadata={
                    k: v
                    for k, v in item.items()
                    if k not in {"question", "answer_text", "evidence"}
                },
            )
            for item in row.get("qa", [])
        ]
        if _is_trace6_path(path):
            questions.extend(_load_consistency_questions(path))
        conversation_id = str(
            row.get("sample_id")
            or row.get("trace_id")
            or path.stem
            or f"story_{index}"
        )
        return AdaptedConversation(
            conversation_id=conversation_id,
            dataset_name=self.dataset_name,
            speaker_a="user",
            speaker_b="assistant",
            units=units,
            questions=questions,
            metadata={"source_path": str(path), "original_session_count": len(_story_session_keys(conversation))},
        )


def _flatten_story_messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for key in _story_session_keys(conversation):
        session = conversation.get(key) or []
        if isinstance(session, list):
            messages.extend(session)
    return messages


def _story_session_keys(conversation: dict[str, Any]) -> list[str]:
    keys = []
    for key, value in conversation.items():
        if not key.startswith("session_"):
            continue
        if key.endswith("_date_time"):
            continue
        if isinstance(value, list):
            keys.append(key)
    return sorted(keys, key=lambda item: int("".join(ch for ch in item if ch.isdigit()) or "0"))


def _story_units_from_messages(
    messages: list[dict[str, Any]],
    conversation: dict[str, Any],
) -> list[AdaptedUnit]:
    if not messages:
        return []
    units: list[AdaptedUnit] = []
    index = 0
    session_number = 1
    date_time = conversation.get("session_1_date_time") or conversation.get("date_time")

    def _message(item: dict[str, Any], fallback_id: str) -> AdaptedMessage:
        return AdaptedMessage(
            source_id=str(item.get("dia_id") or fallback_id),
            speaker=str(item.get("speaker") or item.get("role") or "assistant"),
            text=str(item.get("text") or item.get("content") or ""),
            metadata={k: v for k, v in item.items() if k not in {"speaker", "role", "dia_id", "text", "content"}},
        )

    # Rule 1: first assistant alone becomes S1.
    first = messages[0]
    if str(first.get("speaker") or first.get("role") or "").lower() == "assistant":
        units.append(
            AdaptedUnit(
                unit_id=f"S{session_number}",
                unit_type="session",
                messages=[_message(first, f"D1:{index + 1}")],
                metadata={"date_time": date_time, "story_session_index": session_number},
            )
        )
        session_number += 1
        index = 1

    # Rule 2: each following user + assistant pair becomes one session.
    while index < len(messages):
        chunk = [messages[index]]
        index += 1
        if index < len(messages):
            chunk.append(messages[index])
            index += 1
        unit_messages = [
            _message(item, f"D1:{position}")
            for position, item in enumerate(chunk, start=len(units) + 1)
        ]
        units.append(
            AdaptedUnit(
                unit_id=f"S{session_number}",
                unit_type="session",
                messages=unit_messages,
                metadata={"date_time": date_time, "story_session_index": session_number},
            )
        )
        session_number += 1
    return units


def _story_gold_answers(item: dict[str, Any]) -> list[str]:
    gold: list[str] = []
    answer_text = item.get("answer_text")
    if answer_text is not None and str(answer_text).strip():
        gold.append(str(answer_text).strip())
    answer = item.get("answer")
    if isinstance(answer, list):
        gold.extend(str(value).strip() for value in answer if str(value).strip())
    elif answer is not None and str(answer).strip():
        # Keep letter choice in metadata; prefer answer_text as primary gold when both exist.
        if not gold:
            gold.append(str(answer).strip())
    return gold or [""]


def _is_trace6_path(path: Path) -> bool:
    name = path.name.lower()
    return "trace6" in name


def _load_consistency_questions(trace_path: Path) -> list[AdaptedQuestion]:
    candidates = [
        trace_path.parent / "consistency_memory_50qa.json",
        trace_path.parent.parent / "consistency_memory_50qa.json",
    ]
    consistency_path = next((item for item in candidates if item.exists()), None)
    if consistency_path is None:
        return []
    payload = json.loads(consistency_path.read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else payload
    questions: list[AdaptedQuestion] = []
    for item in items or []:
        question = item.get("question")
        if not question:
            continue
        gold = item.get("reference_answer") or item.get("answer") or item.get("answer_text") or ""
        questions.append(
            AdaptedQuestion(
                question=str(question),
                gold_answers=[str(gold).strip()] if str(gold).strip() else [""],
                evidence=[],
                metadata={
                    "source": "consistency_memory_50qa",
                    **{k: v for k, v in item.items() if k not in {"question", "reference_answer", "answer", "answer_text"}},
                },
            )
        )
    return questions


def adapter_for_path(path: str | Path) -> SourceAdapter:
    path = Path(path)
    name = path.name.lower()
    parts = {part.lower() for part in path.parts}
    if name.endswith(".readable.json"):
        return NovelTurnAdapter()
    if name == "locomo_refined.json":
        return LocomoAdapter()
    if name == "halumem-medium.jsonl":
        return HaluMemAdapter()
    if name.endswith("_final.json") and name.startswith("trace"):
        return StoryQAAdapter()
    if "story_qa" in parts or name == "story_qa":
        return StoryQAAdapter()
    raise ValueError(f"cannot infer source adapter for {path}")
