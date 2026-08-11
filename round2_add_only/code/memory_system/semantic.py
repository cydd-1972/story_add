from __future__ import annotations

import json
import math
import time
import http.client
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .models import BucketType, MemoryRecord
from .store import MemoryStore


@dataclass
class EmbeddingResult:
    vectors: list[list[float]]
    elapsed_ms: float
    raw: dict[str, Any]


class OpenAICompatibleEmbeddingClient:
    def __init__(
        self,
        api_key: str,
        api_base: str,
        model: str,
        dimensions: int = 0,
        max_input_chars: int = 4000,
        batch_size: int = 16,
        timeout_s: int = 120,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.dimensions = dimensions
        self.max_input_chars = max_input_chars
        self.batch_size = batch_size
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def embed(self, texts: list[str]) -> EmbeddingResult:
        url = self._embedding_url()
        vectors: list[list[float]] = []
        raws: list[dict[str, Any]] = []
        elapsed_ms = 0.0
        cleaned = [self._clean_text(text) for text in texts if self._clean_text(text)]
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            batch_vectors, batch_raw, batch_elapsed = self._embed_batch(url, batch)
            vectors.extend(batch_vectors)
            raws.append(batch_raw)
            elapsed_ms += batch_elapsed
        return EmbeddingResult(vectors=vectors, elapsed_ms=elapsed_ms, raw={"batches": raws})

    def _embed_batch(self, url: str, texts: list[str]) -> tuple[list[list[float]], dict[str, Any], float]:
        payload = {"model": self.model, "input": texts}
        if self.dimensions > 0:
            payload["dimensions"] = self.dimensions
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                elapsed_ms = (time.perf_counter() - started) * 1000
                vectors = [item["embedding"] for item in sorted(raw.get("data", []), key=lambda item: item.get("index", 0))]
                return vectors, raw, elapsed_ms
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, http.client.IncompleteRead) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(exc, attempt))
        raise RuntimeError(f"embedding failed for model {self.model}: {last_error}")

    def _clean_text(self, text: str) -> str:
        cleaned = " ".join(text.split()).strip()
        if len(cleaned) > self.max_input_chars:
            return cleaned[: self.max_input_chars]
        return cleaned

    def _embedding_url(self) -> str:
        if self.api_base.endswith("/embeddings"):
            return self.api_base
        if self.api_base.endswith("/v1"):
            return f"{self.api_base}/embeddings"
        return f"{self.api_base}/v1/embeddings"


@dataclass
class SemanticCandidate:
    memory: MemoryRecord
    score: float


class SemanticMemoryRetriever:
    def __init__(
        self,
        store: MemoryStore,
        embedding_client: OpenAICompatibleEmbeddingClient,
        threshold: float = 0.45,
        top_k: int = 5,
        bucket_types: tuple[str, ...] = ("person", "location", "event", "item"),
    ) -> None:
        self.store = store
        self.embedding_client = embedding_client
        self.threshold = threshold
        self.top_k = top_k
        self.bucket_types = bucket_types

    def retrieve_existing(self, query: str) -> dict[BucketType, list[SemanticCandidate]]:
        results: dict[BucketType, list[SemanticCandidate]] = {bucket: [] for bucket in self.bucket_types}
        if not self.store.memories:
            return results
        query_vector = self.embedding_client.embed([query]).vectors
        if not query_vector:
            return results
        query_embedding = query_vector[0]
        cached_vectors = self._memory_vectors()
        if len(cached_vectors) != len(self.store.memories):
            return results
        scored = [SemanticCandidate(memory=memory, score=_cosine(query_embedding, vector)) for memory, vector in zip(self.store.memories, cached_vectors)]
        for candidate in scored:
            if candidate.score >= self.threshold:
                results.setdefault(candidate.memory.data.bucket_type, []).append(candidate)
        for bucket_type in results:
            results[bucket_type].sort(key=lambda item: item.score, reverse=True)
            results[bucket_type] = results[bucket_type][: self.top_k]
        return results

    def _memory_vectors(self) -> list[list[float]]:
        missing: list[MemoryRecord] = [memory for memory in self.store.memories if memory.id not in self.store.embedding_cache]
        if missing:
            texts = [_record_text(memory) for memory in missing]
            vectors = self.embedding_client.embed(texts).vectors
            for memory, vector in zip(missing, vectors):
                self.store.embedding_cache[memory.id] = vector
        return [self.store.embedding_cache[memory.id] for memory in self.store.memories if memory.id in self.store.embedding_cache]


def embedding_search_items(
    query: str,
    items: list[dict[str, Any]],
    embedding_client: OpenAICompatibleEmbeddingClient,
    top_k: int,
    cache: dict[str, list[float]] | None = None,
) -> list[dict[str, Any]]:
    if not items:
        return []
    vector_cache = cache if cache is not None else {}
    query_vectors = embedding_client.embed([query]).vectors
    if not query_vectors:
        return []
    query_vector = query_vectors[0]
    missing = [item for item in items if str(item.get("id")) not in vector_cache]
    if missing:
        vectors = embedding_client.embed([_item_text(item) for item in missing]).vectors
        for item, vector in zip(missing, vectors):
            vector_cache[str(item.get("id"))] = vector
    scored = []
    for item in items:
        item_id = str(item.get("id"))
        vector = vector_cache.get(item_id)
        if vector is None:
            continue
        score = _cosine(query_vector, vector)
        enriched = dict(item)
        enriched["similarity_score"] = score
        scored.append(enriched)
    scored.sort(key=lambda item: item["similarity_score"], reverse=True)
    return scored[:top_k]


def _record_text(memory: MemoryRecord) -> str:
    content = "\n".join(child.text for child in memory.data.content)
    return f"{memory.data.bucket_type}: {memory.data.bucket_key}\n{content}"


def _item_text(item: dict[str, Any]) -> str:
    text = "\n".join(
        str(part)
        for part in [
            item.get("bucket_type"),
            item.get("bucket_key"),
            item.get("text"),
        ]
        if part
    )
    cleaned = " ".join(text.split()).strip()
    return cleaned[:1200]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _retry_delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 1.0)
            except ValueError:
                pass
        return 10.0 * (attempt + 1)
    return 1.5 * (attempt + 1)
