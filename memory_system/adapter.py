from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Turn


def load_readable_turns(path: str | Path) -> list[Turn]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    playthrough_id = data.get("playthrough_id", "playthrough")
    turns: list[Turn] = []
    for raw_turn in data.get("turns", []):
        turn_no = int(raw_turn["turn"])
        narrative = raw_turn.get("narrative", {})
        user_input = _first_user_message(narrative.get("input", {}).get("messages", []))
        narrative_text = str(narrative.get("output", {}).get("visible_text", "") or "")
        turns.append(
            Turn(
                turn=turn_no,
                user_input=user_input,
                narrative_text=narrative_text,
                user_id=f"{playthrough_id}_turn_{turn_no}_user",
                narrative_id=f"{playthrough_id}_turn_{turn_no}_narrative",
            )
        )
    return turns


def _first_user_message(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content", "") or "")
    return ""
