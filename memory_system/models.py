from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# Bucket names are runtime-configurable for write-ablation experiments. The
# default remains person/location/event/item, but runners may opt into
# capability-oriented buckets through V6_BUCKET_TYPES.
BucketType = str
Action = Literal["ADD", "UPDATE"]

NULL_ID = "null"


@dataclass
class SourceMessage:
    id: str
    turn: int
    role: Literal["user", "narrative", "assistant"]
    text: str
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {"id": self.id, "turn": self.turn, "role": self.role, "text": self.text}
        if self.session_id:
            payload["session_id"] = self.session_id
        return payload


@dataclass
class MemoryChild:
    id: str
    text: str
    source_ids: list[str]
    anchor_time: str = "UNKNOWN"
    resolved_time: str = "UNKNOWN"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryChild":
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            source_ids=_normalize_source_ids(data),
            anchor_time=str(data.get("anchor_time") or "UNKNOWN"),
            resolved_time=str(data.get("resolved_time") or "UNKNOWN"),
        )

    @property
    def source_id(self) -> str:
        return self.source_ids[0] if self.source_ids else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_ids": list(self.source_ids),
            "source_id": self.source_id,
            "anchor_time": self.anchor_time,
            "resolved_time": self.resolved_time,
        }


def _normalize_source_ids(data: dict[str, Any]) -> list[str]:
    raw = data.get("source_ids")
    if raw is None and data.get("source_id") is not None:
        raw = [data.get("source_id")]
    if raw is None:
        raise ValueError("missing source_ids/source_id")
    if isinstance(raw, str):
        values = [raw]
    else:
        values = [str(item) for item in raw]
    return _dedupe_source_ids(values)


def _dedupe_source_ids(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    if not result:
        raise ValueError("source_ids cannot be empty")
    return result


def merge_source_ids(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    for group in groups:
        merged.extend(group)
    return _dedupe_source_ids(merged)


@dataclass
class MemoryData:
    bucket_type: BucketType
    bucket_key: str
    action: Action
    content: list[MemoryChild] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryData":
        bucket_type = str(data["bucket_type"]).strip()
        if not bucket_type:
            raise ValueError("bucket_type cannot be empty")
        action = data["action"]
        if action not in {"ADD", "UPDATE"}:
            raise ValueError(f"invalid action: {action}")
        return cls(
            bucket_type=bucket_type,
            bucket_key=str(data["bucket_key"]),
            action=action,
            content=[MemoryChild.from_dict(item) for item in data.get("content", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_type": self.bucket_type,
            "bucket_key": self.bucket_key,
            "action": self.action,
            "content": [item.to_dict() for item in self.content],
        }


@dataclass
class MemoryRecord:
    id: str
    data: MemoryData

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryRecord":
        return cls(id=str(data["id"]), data=MemoryData.from_dict(data["data"]))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "data": self.data.to_dict()}


@dataclass
class Turn:
    turn: int
    user_input: str
    narrative_text: str
    user_id: str
    narrative_id: str

    @property
    def query_text(self) -> str:
        return "\n".join(part for part in [self.user_input, self.narrative_text] if part)

    def current_messages(self) -> list[SourceMessage]:
        return [
            SourceMessage(id=self.user_id, turn=self.turn, role="user", text=self.user_input),
            SourceMessage(id=self.narrative_id, turn=self.turn, role="narrative", text=self.narrative_text),
        ]
