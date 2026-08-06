from __future__ import annotations

import json
import re
from typing import Any, Protocol

from .models import BucketType, MemoryRecord
from .prompts import PromptBuilder


class ModelClient(Protocol):
    def complete(self, prompt: str) -> str | None:
        ...


class NoopModelClient:
    def complete(self, prompt: str) -> str | None:
        return None


class FreeformMemoryWriter:
    """Store the model's unconstrained response as one memory for the current unit."""

    def __init__(self, prompt_builder: PromptBuilder, model_client: ModelClient) -> None:
        self.prompt_builder = prompt_builder
        self.model_client = model_client

    def write(self, current_turn: Any) -> MemoryRecord | None:
        prompt = self.prompt_builder.build_freeform(current_turn)
        raw_output = None
        for _ in range(2):
            raw_output = self.model_client.complete(prompt)
            if raw_output and raw_output.strip():
                break
        if not raw_output or not raw_output.strip():
            return None
        source_ids = [
            str(getattr(message, "source_id", "")).strip()
            for message in getattr(current_turn, "messages", [])
            if str(getattr(message, "source_id", "")).strip()
        ]
        unit_id = str(getattr(current_turn, "unit_id", "memory")).strip() or "memory"
        return MemoryRecord.from_dict(
            {
                "id": "null",
                "data": {
                    "bucket_type": "memory",
                    "bucket_key": unit_id,
                    "action": "ADD",
                    "content": [
                        {
                            "id": "null",
                            "text": raw_output.strip(),
                            "source_ids": source_ids,
                        }
                    ],
                },
            }
        )


class BucketWriter:
    def __init__(self, prompt_builder: PromptBuilder, model_client: ModelClient) -> None:
        self.prompt_builder = prompt_builder
        self.model_client = model_client

    def write(
        self,
        bucket_type: BucketType,
        bucket_key: str,
        retrieved_memory: list[dict],
        history_turns: list[Any],
        current_turn: Any,
        speaker_a: str = "user",
        speaker_b: str = "assistant",
    ) -> MemoryRecord | None:
        prompt = self.prompt_builder.build(
            bucket_type=bucket_type,
            retrieved_memory=retrieved_memory,
            history_turns=history_turns,
            current_turn=current_turn,
            bucket_key=bucket_key,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
        )
        raw_output = self.model_client.complete(prompt)
        if not raw_output:
            return None
        payload = _parse_json_object(raw_output)
        _normalize_operation_payload(payload, bucket_type, retrieved_memory, current_turn)
        return MemoryRecord.from_dict(payload)

    def write_bucket(
        self,
        bucket_type: BucketType,
        retrieved_memory: list[dict],
        history_turns: list[Any],
        current_turn: Any,
        speaker_a: str = "user",
        speaker_b: str = "assistant",
    ) -> MemoryRecord | None:
        prompt = self.prompt_builder.build(
            bucket_type=bucket_type,
            retrieved_memory=retrieved_memory,
            history_turns=history_turns,
            current_turn=current_turn,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
        )
        raw_output = self.model_client.complete(prompt)
        if not raw_output:
            return None
        payload = _parse_json_object(raw_output)
        _normalize_operation_payload(payload, bucket_type, retrieved_memory, current_turn)
        return MemoryRecord.from_dict(payload)


class CoordinatedBucketWriter:
    def __init__(self, prompt_builder: PromptBuilder, model_client: ModelClient) -> None:
        self.prompt_builder = prompt_builder
        self.model_client = model_client

    def write_buckets(
        self,
        bucket_types: tuple[BucketType, ...],
        retrieved_memory: dict[str, list[dict]],
        history_turns: list[Any],
        current_turn: Any,
        speaker_a: str = "user",
        speaker_b: str = "assistant",
    ) -> tuple[list[MemoryRecord], list[str]]:
        prompt = self.prompt_builder.build_coordinated(
            retrieved_memory=retrieved_memory,
            history_turns=history_turns,
            current_turn=current_turn,
            speaker_a=speaker_a,
            speaker_b=speaker_b,
        )
        payload = None
        parse_error: Exception | None = None
        # Compatible endpoints may return either an empty success body or a
        # malformed JSON object. Retry the identical idempotent prompt once and
        # only accept a complete parseable response.
        for _ in range(2):
            raw_output = self.model_client.complete(prompt)
            if not raw_output:
                continue
            try:
                payload = _parse_json_object(raw_output)
                break
            except Exception as exc:
                parse_error = exc
        if payload is None:
            if parse_error is not None:
                raise parse_error
            return [], ["empty coordinated writer response"]
        allowed = set(bucket_types)
        bucket_for_kind = {
            "profile": "profile",
            "person": "profile",
            "persona": "profile",
            "current_state": "timeline",
            "state": "timeline",
            "transition": "timeline",
            "event": "timeline",
            "plan": "timeline",
            "attempt": "timeline",
            "habit": "preference",
            "preference": "preference",
            "preferences": "preference",
            "relationship": "relationship",
            "relations": "relationship",
            "evidence": "evidence",
            "observation": "evidence",
            "rule": "evidence",
            "fact": "evidence",
            "facts": "evidence",
            "list": "list",
            "lists": "list",
        }
        raw_operations = payload.get("operations")
        if raw_operations is None and isinstance(payload.get("facts"), list):
            raw_operations = _flat_facts_to_operations(
                payload["facts"],
                retrieved_memory,
                current_turn,
                allowed,
                bucket_for_kind,
            )
        if not isinstance(raw_operations, list):
            raise ValueError("coordinated writer operations must be a list")

        records: list[MemoryRecord] = []
        errors: list[str] = []
        for index, operation in enumerate(raw_operations):
            if not isinstance(operation, dict) or not isinstance(operation.get("data"), dict):
                errors.append(f"operation {index} is not a parent-child object")
                continue
            bucket_type = str(operation["data"].get("bucket_type", ""))
            if bucket_type not in allowed:
                bucket_type = bucket_for_kind.get(bucket_type, "evidence")
                operation["data"]["bucket_type"] = bucket_type
            try:
                _normalize_operation_payload(
                    operation,
                    bucket_type,
                    retrieved_memory.get(bucket_type, []),
                    current_turn,
                )
                records.append(MemoryRecord.from_dict(operation))
            except Exception as exc:
                errors.append(f"operation {index}: {exc}")
        return records, errors


def _flat_facts_to_operations(
    facts: list[Any],
    retrieved_memory: dict[str, list[dict]],
    current_turn: Any,
    allowed: set[str],
    bucket_for_kind: dict[str, str],
) -> list[dict[str, Any]]:
    """Assemble flat model facts into deterministic parent-child operations."""
    allowed_kinds_by_bucket = {
        "timeline": {"current_state", "transition", "event", "plan", "attempt"},
        "list": {"list"},
        "relationship": {"relationship"},
        "preference": {"preference", "habit"},
        "profile": {"profile"},
        "evidence": {"evidence", "observation", "rule"},
    }
    default_kind_by_bucket = {
        "timeline": "event",
        "list": "list",
        "relationship": "relationship",
        "preference": "preference",
        "profile": "profile",
        "evidence": "evidence",
    }
    allowed_statuses = {"observed", "asserted", "reported", "planned", "hypothetical"}
    allowed_validities = {"current", "historical", "pending", "resolved", "unknown"}
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for raw_fact in facts:
        if not isinstance(raw_fact, dict):
            continue
        kind = str(raw_fact.get("kind", "evidence")).strip() or "evidence"
        bucket_type = str(raw_fact.get("bucket_type", raw_fact.get("bucket", "evidence"))).strip()
        known_kinds = set().union(*allowed_kinds_by_bucket.values())
        # A valid semantic kind is a stronger routing signal than a mismatched
        # bucket label. Unknown schema placeholders never get that authority.
        if kind in known_kinds:
            bucket_type = bucket_for_kind.get(kind, bucket_type)
        if bucket_type not in allowed:
            bucket_type = bucket_for_kind.get(kind, "evidence")
        valid_kinds = allowed_kinds_by_bucket.get(bucket_type, {bucket_type})
        if kind not in valid_kinds:
            kind = default_kind_by_bucket.get(bucket_type, bucket_type)
        bucket_key = str(raw_fact.get("bucket_key", raw_fact.get("owner_key", "topic"))).strip() or "topic"
        role_key = bucket_key.casefold()
        if role_key == "speakera":
            bucket_key = "player_protagonist"
        elif role_key == "speakerb":
            bucket_key = "story_event"
        natural_text = str(raw_fact.get("text", "")).strip()
        if not natural_text:
            continue
        status = str(raw_fact.get("status", "observed")).strip() or "observed"
        if status not in allowed_statuses:
            status = "observed"
        validity = str(raw_fact.get("validity", "unknown")).strip() or "unknown"
        if validity not in allowed_validities:
            validity = "unknown"
        fact_key = str(raw_fact.get("fact_key", "")).strip()
        if not fact_key:
            normalized_text = re.sub(r"\s+", " ", natural_text).casefold()[:96]
            fact_key = f"{kind}:{normalized_text}"
        fact_key = fact_key.replace("]", "").replace("[", "")
        fact_key = re.sub(r"(?i)^speakerA(?=\.|$)", "player_protagonist", fact_key)
        fact_key = re.sub(r"(?i)^speakerB(?=\.|$)", "story_event", fact_key)
        sources = raw_fact.get("source_ids", raw_fact.get("sources", []))
        if isinstance(sources, str):
            sources = [sources]
        keyed_children = grouped.setdefault((bucket_type, bucket_key), {})
        normalized_key = fact_key.casefold()
        if normalized_key in keyed_children and natural_text not in keyed_children[normalized_key]["text"]:
            # A repeatable relation such as possession/list membership sometimes
            # receives one generic fact_key for multiple objects. Preserve every
            # proposition instead of letting the later item overwrite the first.
            suffix = re.sub(r"\W+", "_", natural_text.casefold()).strip("_")[:48]
            candidate = f"{fact_key}.{suffix or len(keyed_children) + 1}"
            serial = 2
            while candidate.casefold() in keyed_children:
                candidate = f"{fact_key}.{suffix or 'item'}_{serial}"
                serial += 1
            fact_key = candidate
            normalized_key = fact_key.casefold()
        text = f"[fact_key={fact_key}] [kind={kind}] [status={status}] [validity={validity}] :: {natural_text}"
        keyed_children[normalized_key] = {
            "id": "null",
            "text": text,
            "source_ids": list(sources) if isinstance(sources, list) else [],
        }

    operations: list[dict[str, Any]] = []
    for (bucket_type, bucket_key), keyed_children in grouped.items():
        parents = []
        for item in retrieved_memory.get(bucket_type, []):
            memory = item.get("memory", item) if isinstance(item, dict) else {}
            if isinstance(memory, dict):
                parents.append(memory)
        target = next(
            (
                parent
                for parent in parents
                if str(parent.get("data", {}).get("bucket_key", "")).strip().casefold()
                == bucket_key.casefold()
            ),
            None,
        )
        if target is not None:
            existing_by_key = {}
            for child in target.get("data", {}).get("content", []):
                if not isinstance(child, dict):
                    continue
                match = re.match(r"^\[fact_key=([^\]]+)\]", str(child.get("text", "")))
                if match:
                    existing_by_key[match.group(1).casefold()] = str(child.get("id", "null"))
            for fact_key, child in keyed_children.items():
                child["id"] = existing_by_key.get(fact_key, "null")
        operations.append(
            {
                "id": str(target.get("id")) if target is not None else "null",
                "data": {
                    "bucket_type": bucket_type,
                    "bucket_key": (
                        target.get("data", {}).get("bucket_key", bucket_key)
                        if target is not None
                        else bucket_key
                    ),
                    "action": "UPDATE" if target is not None else "ADD",
                    "content": list(keyed_children.values()),
                },
            }
        )
    return operations

def _parse_json_object(raw_output: str) -> dict:
    text = raw_output.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = _repair_json_delimiters(text)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            # Some small models append a second explanation/object after valid JSON.
            value, _ = json.JSONDecoder().raw_decode(repaired.lstrip())
            return value


def _repair_json_delimiters(text: str) -> str:
    """Insert only missing structural closers; never alter quoted JSON content."""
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
                quote_is_internal = (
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
                    # Novel dialogue is sometimes copied with raw quotes inside JSON text.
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


def _normalize_operation_payload(
    payload: dict[str, Any],
    bucket_type: BucketType,
    retrieved_memory: list[dict],
    current_turn: Any,
) -> None:
    """Repair common schema slips without inventing facts outside the current turn."""
    data = payload.get("data")
    if not isinstance(data, dict):
        return
    data["bucket_type"] = str(bucket_type)
    content = data.get("content")
    if not isinstance(content, list):
        return

    inherited_sources = data.pop("source_ids", None)
    if inherited_sources is None and data.get("source_id") is not None:
        inherited_sources = [data.pop("source_id")]
    if isinstance(inherited_sources, str):
        inherited_sources = [inherited_sources]
    turn_sources = [
        str(getattr(message, "source_id", "")).strip()
        for message in getattr(current_turn, "messages", [])
        if str(getattr(message, "source_id", "")).strip()
    ]
    fallback_sources = list(inherited_sources or turn_sources)

    retrieved_parents = []
    for item in retrieved_memory:
        memory = item.get("memory", item) if isinstance(item, dict) else {}
        if isinstance(memory, dict):
            retrieved_parents.append(memory)
    parent_id = str(payload.get("id", "null"))
    target = next((memory for memory in retrieved_parents if str(memory.get("id")) == parent_id), None)

    if target is None:
        payload["id"] = "null"
        data["action"] = "ADD"
        for child in content:
            if isinstance(child, dict):
                child["id"] = "null"
        _normalize_child_sources(content, fallback_sources, turn_sources, {})
        return

    target_data = target.get("data", {})
    data["action"] = "UPDATE"
    data["bucket_key"] = target_data.get("bucket_key", data.get("bucket_key", ""))
    allowed_child_ids = {
        str(child.get("id"))
        for child in target_data.get("content", [])
        if isinstance(child, dict)
    }
    existing_children = {
        str(child.get("id")): child
        for child in target_data.get("content", [])
        if isinstance(child, dict)
    }
    for child in content:
        if not isinstance(child, dict):
            continue
        child_id = str(child.get("id", "null"))
        if child_id not in allowed_child_ids:
            child["id"] = "null"

    _normalize_child_sources(content, fallback_sources, turn_sources, existing_children)


def _normalize_child_sources(
    content: list[Any],
    fallback_sources: list[str],
    turn_sources: list[str],
    existing_children: dict[str, dict[str, Any]],
) -> None:
    current_set = set(turn_sources)
    for child in content:
        if not isinstance(child, dict):
            continue
        raw_sources = child.get("source_ids")
        if raw_sources is None and child.get("source_id") is not None:
            raw_sources = [child.get("source_id")]
        if raw_sources is None:
            raw_sources = fallback_sources
        if isinstance(raw_sources, str):
            raw_sources = [raw_sources]
        current_sources = [str(value) for value in raw_sources if str(value) in current_set]
        child_id = str(child.get("id", "null"))
        historical = list(existing_children.get(child_id, {}).get("source_ids", []))
        merged = list(dict.fromkeys([*historical, *(current_sources or turn_sources)]))
        child["source_ids"] = merged
        child.pop("source_id", None)
