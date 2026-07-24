from __future__ import annotations

import json
from typing import Any, Protocol

from .models import BucketType, MemoryRecord
from .prompts import PromptBuilder


class ModelClient(Protocol):
    def complete(self, prompt: str) -> str | None:
        ...


class NoopModelClient:
    def complete(self, prompt: str) -> str | None:
        return None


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
        return MemoryRecord.from_dict(_parse_json_object(raw_output))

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
        return MemoryRecord.from_dict(_parse_json_object(raw_output))


def _parse_json_object(raw_output: str) -> dict:
    text = raw_output.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)
