from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .models import NULL_ID, MemoryChild, MemoryRecord, SourceMessage, merge_source_ids


class MemoryStore:
    def __init__(
        self,
        memories: list[MemoryRecord] | None = None,
        sources: dict[str, SourceMessage] | None = None,
    ) -> None:
        self.memories = memories or []
        self.sources = sources or {}
        self.embedding_cache: dict[str, list[float]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "MemoryStore":
        file_path = Path(path)
        if not file_path.exists():
            return cls()
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryStore":
        memories = [MemoryRecord.from_dict(item) for item in data.get("memories", [])]
        sources = {
            key: SourceMessage(
                id=value["id"],
                turn=int(value["turn"]),
                role=value["role"],
                text=value["text"],
                session_id=value.get("session_id"),
            )
            for key, value in data.get("sources", {}).items()
        }
        return cls(memories=memories, sources=sources)

    def save(self, path: str | Path) -> None:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "memories": [memory.to_dict() for memory in self.memories],
            "sources": {key: source.to_dict() for key, source in self.sources.items()},
        }

    def add_sources(self, messages: list[SourceMessage]) -> None:
        for message in messages:
            self.sources[message.id] = message

    def find_parent(self, bucket_type: str, bucket_key: str) -> MemoryRecord | None:
        for memory in self.memories:
            if memory.data.bucket_type == bucket_type and memory.data.bucket_key == bucket_key:
                return memory
        return None

    def apply_operation(self, operation: MemoryRecord) -> MemoryRecord | None:
        if not operation.data.content:
            return None
        self._validate_source_ids(operation)
        if operation.data.action == "ADD":
            return self._apply_add(operation)
        return self._apply_update(operation)

    def _apply_add(self, operation: MemoryRecord) -> MemoryRecord:
        if operation.id != NULL_ID:
            raise ValueError("ADD operation parent id must be 'null'")
        existing = self.find_parent(operation.data.bucket_type, operation.data.bucket_key)
        if existing is not None:
            operation.id = existing.id
            operation.data.action = "UPDATE"
            return self._apply_update(operation)
        operation.id = self._new_id("parent")
        for child in operation.data.content:
            child.id = self._new_id("child")
        self.memories.append(operation)
        return operation

    def _apply_update(self, operation: MemoryRecord) -> MemoryRecord:
        if operation.id == NULL_ID:
            raise ValueError("UPDATE operation parent id cannot be 'null'")
        target = next((memory for memory in self.memories if memory.id == operation.id), None)
        if target is None:
            raise ValueError(f"UPDATE parent id not found: {operation.id}")
        if target.data.bucket_type != operation.data.bucket_type:
            raise ValueError("UPDATE bucket_type does not match existing parent")
        if target.data.bucket_key != operation.data.bucket_key:
            raise ValueError("UPDATE bucket_key does not match existing parent")
        children_by_id = {child.id: child for child in target.data.content}
        for incoming in operation.data.content:
            if incoming.id == NULL_ID:
                target.data.content.append(
                    MemoryChild(
                        id=self._new_id("child"),
                        text=incoming.text,
                        source_ids=list(incoming.source_ids),
                        anchor_time=incoming.anchor_time,
                        resolved_time=incoming.resolved_time,
                    )
                )
            elif incoming.id in children_by_id:
                existing = children_by_id[incoming.id]
                existing.text = incoming.text
                # Never drop historical source ids on UPDATE.
                existing.source_ids = merge_source_ids(existing.source_ids, incoming.source_ids)
                existing.anchor_time = incoming.anchor_time
                existing.resolved_time = incoming.resolved_time
            else:
                raise ValueError(f"UPDATE child id not found: {incoming.id}")
        target.data.action = "UPDATE"
        return target

    def _validate_source_ids(self, operation: MemoryRecord) -> None:
        missing = [
            source_id
            for child in operation.data.content
            for source_id in child.source_ids
            if source_id not in self.sources
        ]
        if missing:
            raise ValueError(f"operation source_id not found in current/source store: {missing}")

    @staticmethod
    def _new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex}"
