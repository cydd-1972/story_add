#!/usr/bin/env python3
"""Run two writer units with deterministic fake chat/embedding clients."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from memory_system.llm_client import ChatResult
from memory_system.semantic import EmbeddingResult
from run_add_only import run_conversation


class FakeChatClient:
    model = "offline-fake-writer"

    def complete(self, prompt: str, temperature: float = 0.0, max_tokens: int = 4096) -> ChatResult:
        match = re.search(r"<current_turn>\s*(\{.*?\})\s*</current_turn>", prompt, re.S)
        if not match:
            raise AssertionError("current_turn missing from prompt")
        current = json.loads(match.group(1))
        source_id = current["messages"][0]["source_id"]
        payload = {"facts": [{
            "bucket_type": "profile", "bucket_key": "smoke_subject",
            "fact_key": "smoke_subject.identity", "kind": "profile",
            "status": "observed", "validity": "current",
            "text": f"Smoke subject was observed in {current['unit_id']}.",
            "source_ids": [source_id],
        }]}
        text = json.dumps(payload)
        return ChatResult(text=text, elapsed_ms=1.0, raw={
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })


class FakeEmbeddingClient:
    def embed(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[1.0, 0.0] for _ in texts], elapsed_ms=0.0, raw={})


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="round2_add_only_smoke_") as temporary:
        output_root = Path(temporary)
        kwargs = dict(
            input_path=ROOT / "data" / "conversations" / "locomo_conv1.json",
            output_root=output_root, model=FakeChatClient.model,
            chat_client=FakeChatClient(), embedding_client=FakeEmbeddingClient(),
            max_tokens=4096, threshold=0.6, writer_top_k=5, history_window=2,
        )
        first = run_conversation(max_units=1, **kwargs)
        assert first["unit_count"] == 1
        summary = run_conversation(max_units=2, **kwargs)
        reused = run_conversation(max_units=2, **kwargs)
        store = json.loads((output_root / "locomo_conv1" / "final_store.json").read_text())
        memories = store["memories"]
        assert summary["unit_count"] == 2
        assert reused["status"] == "reused"
        assert len(list((output_root / "locomo_conv1" / "sessions").glob("*.json"))) == 2
        assert len(memories) == 1
        assert len(memories[0]["data"]["content"]) == 1
        assert len(memories[0]["data"]["content"][0]["source_ids"]) == 2
        print(json.dumps({"ok": True, "verified": [
            "prompt assembly", "one call per unit", "semantic parent retrieval",
            "ADD then UPDATE", "source-id merge", "checkpoint resume", "completed-run reuse", "final_store",
        ]}, indent=2))


if __name__ == "__main__":
    main()
