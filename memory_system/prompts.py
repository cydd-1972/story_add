from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import BucketType

DEFAULT_PROMPT_FILES: dict[str, str] = {
    "person": "person_bucket_prompt.txt",
    "location": "location_bucket_prompt.txt",
    "event": "event_bucket_prompt.txt",
    "item": "item_bucket_prompt.txt",
}


def prompt_file_for_bucket(bucket_type: str) -> str:
    return DEFAULT_PROMPT_FILES.get(bucket_type, f"{bucket_type}_bucket_prompt.txt")


class PromptBuilder:
    def __init__(self, prompt_dir: str | Path) -> None:
        self.prompt_dir = Path(prompt_dir)

    def load_system_prompt(self, bucket_type: BucketType) -> str:
        prompt_path = self.prompt_dir / prompt_file_for_bucket(bucket_type)
        return prompt_path.read_text(encoding="utf-8")

    def build(
        self,
        bucket_type: BucketType,
        retrieved_memory: list[dict[str, Any]],
        history_turns: list[Any],
        current_turn: Any,
        bucket_key: str | None = None,
        speaker_a: str = "user",
        speaker_b: str = "assistant",
    ) -> str:
        system_prompt = self.load_system_prompt(bucket_type)
        system_prompt = system_prompt.replace("{speaker_a}", speaker_a).replace("{speaker_b}", speaker_b)
        return "\n\n".join(
            [
                "<system_prompt>",
                system_prompt,
                "\n\nReturn one complete valid JSON object only. Do not use Markdown or code fences. "
                "The JSON must exactly follow the parent-child bucket schema and must be parseable by json.loads. "
                "Every content child must include text, source_ids, anchor_time, and resolved_time. "
                "source_ids is an array of utterance ids; each message in a session is its own source. "
                "On UPDATE of an existing child, keep all historical source_ids and append new ones. "
                "Keep relative time expressions in text; use anchor_time from current_turn metadata. "
                "Use resolved_time only when it is directly derivable, otherwise use UNKNOWN.",
                "</system_prompt>",
                "<retrieved_memory>",
                json.dumps(retrieved_memory, ensure_ascii=False, indent=2),
                "</retrieved_memory>",
                "<history_turn>",
                json.dumps([_unit_to_dict(turn) for turn in history_turns], ensure_ascii=False, indent=2),
                "</history_turn>",
                "<current_turn>",
                json.dumps(_unit_to_dict(current_turn), ensure_ascii=False, indent=2),
                "</current_turn>",
            ]
        )

    def build_coordinated(
        self,
        retrieved_memory: dict[str, list[dict[str, Any]]],
        history_turns: list[Any],
        current_turn: Any,
        speaker_a: str = "user",
        speaker_b: str = "assistant",
    ) -> str:
        system_prompt = (self.prompt_dir / "coordinated_bucket_prompt.txt").read_text(encoding="utf-8")
        system_prompt = system_prompt.replace("{speaker_a}", speaker_a).replace("{speaker_b}", speaker_b)
        return "\n\n".join(
            [
                "<system_prompt>",
                system_prompt,
                "\n\nReturn one complete valid JSON object only. Do not use Markdown or code fences.",
                "</system_prompt>",
                "<retrieved_memory_by_bucket>",
                json.dumps(retrieved_memory, ensure_ascii=False, indent=2),
                "</retrieved_memory_by_bucket>",
                "<history_turn>",
                json.dumps([_unit_to_dict(turn) for turn in history_turns], ensure_ascii=False, indent=2),
                "</history_turn>",
                "<current_turn>",
                json.dumps(_unit_to_dict(current_turn), ensure_ascii=False, indent=2),
                "</current_turn>",
            ]
        )

    def build_freeform(self, current_turn: Any) -> str:
        system_prompt = (self.prompt_dir / "freeform_prompt.txt").read_text(encoding="utf-8")
        return "\n\n".join(
            [
                system_prompt,
                json.dumps(_unit_to_dict(current_turn), ensure_ascii=False, indent=2),
            ]
        )


def _unit_to_dict(unit: Any) -> dict[str, Any]:
    if hasattr(unit, "to_dict"):
        return unit.to_dict()
    messages = [message.to_dict() for message in unit.current_messages()]
    return {
        "unit_id": str(getattr(unit, "turn", getattr(unit, "unit_id", ""))),
        "unit_type": "turn" if hasattr(unit, "turn") else str(getattr(unit, "unit_type", "unit")),
        "messages": messages,
    }
