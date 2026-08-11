from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "memory_system" / "semantic.py").is_file():
            return parent
    raise RuntimeError("Run this reference inside the story_add repository")


PROJECT_ROOT = _project_root()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from memory_system.semantic import SemanticMemoryRetriever  # noqa: E402
from build_opus_round2_sft_materials import clean_retrieval  # noqa: E402


def build_retrieved_memory_by_bucket(
    *,
    store: Any,
    embedding_client: Any,
    current_turn: Any,
    bucket_types: tuple[str, ...],
    dataset_id: str,
    keep_status: bool,
    threshold: float = 0.6,
    top_k_per_bucket: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Reproduce the writer retrieval and the SFT-facing serialization."""
    query = current_turn.query_text
    retriever = SemanticMemoryRetriever(
        store,
        embedding_client,
        threshold=threshold,
        top_k=top_k_per_bucket,
        bucket_types=bucket_types,
    )
    candidates = retriever.retrieve_existing(query)
    raw_by_bucket = {
        bucket: [
            {"score": candidate.score, "memory": candidate.memory.to_dict()}
            for candidate in candidates.get(bucket, [])
        ]
        for bucket in bucket_types
    }
    return clean_retrieval(raw_by_bucket, dataset_id, keep_status)
