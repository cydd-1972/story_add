from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# English words / digits / Chinese characters (char-level for CJK).
TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


class BM25Okapi:
    """Okapi BM25 over an in-memory tokenized corpus."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.n_docs = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus]
        self.df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for token in freq:
                self.df[token] += 1
        self.idf = {
            token: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for token, df in self.df.items()
        }

    def get_scores(self, query: list[str]) -> list[float]:
        if not self.n_docs:
            return []
        scores = [0.0] * self.n_docs
        query_tf = Counter(query)
        for token, qtf in query_tf.items():
            idf = self.idf.get(token)
            if idf is None:
                continue
            for index, freq in enumerate(self.doc_freqs):
                tf = freq.get(token, 0)
                if tf == 0:
                    continue
                dl = self.doc_len[index]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl) if self.avgdl else tf + self.k1
                scores[index] += idf * (tf * (self.k1 + 1.0) / denom) * qtf
        return scores


def sparse_search_items(
    query: str,
    items: list[dict[str, Any]],
    top_k: int,
    *,
    text_fn: Any | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """BM25 ranking with the same return shape as embedding_search_items."""
    if not items or top_k <= 0:
        return []
    resolve_text = text_fn or _default_item_text
    corpus = [tokenize(resolve_text(item)) for item in items]
    bm25 = BM25Okapi(corpus, k1=k1, b=b)
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(items)), key=lambda index: scores[index], reverse=True)
    selected: list[dict[str, Any]] = []
    for index in ranked[:top_k]:
        if scores[index] <= 0:
            continue
        enriched = dict(items[index])
        enriched["similarity_score"] = float(scores[index])
        selected.append(enriched)
    # If everything scored 0, still return top_k by original order fallback empty.
    if not selected and items:
        # Keep deterministic empty-ish behavior: return nothing rather than random docs.
        return []
    return selected


def _default_item_text(item: dict[str, Any]) -> str:
    text = "\n".join(
        str(part)
        for part in [
            item.get("bucket_type"),
            item.get("bucket_key"),
            item.get("text"),
        ]
        if part
    )
    return " ".join(text.split()).strip()
