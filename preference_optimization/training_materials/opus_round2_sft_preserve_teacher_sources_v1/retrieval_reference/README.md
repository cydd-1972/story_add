# Writer retrieval reference

This directory documents how `retrieved_memory_by_bucket` was produced for the Round2 writer. It is not all historical memory.

## Exact experiment path

For each current session:

1. Build the query by joining every non-empty current-session message text with a newline (`AdaptedUnit.query_text`).
2. Embed that query using the run's configured OpenAI-compatible embedding client.
3. Represent every existing parent memory as `bucket_type: bucket_key` followed by all child texts separated by newlines.
4. Embed missing parent-memory representations and cache vectors by parent memory ID.
5. Compute cosine similarity between the query and every parent memory.
6. Keep candidates with cosine score >= `0.6`.
7. Group candidates by the six bucket types, sort each bucket descending by score, and keep at most `5` parents per bucket.
8. Serialize each result as `{score, memory}` and pass it to the coordinated Round2 writer.

The source runners instantiate `BucketBenchmarkRunner` without overriding its writer defaults, so the archive uses threshold `0.6` and Top-5 **per bucket**. The embedding model/base/key came from the runtime environment and was not persisted in the candidate archive; therefore the exact historical embedding model cannot be proven from these training files alone. The already-produced candidate membership and cosine scores are preserved in every JSONL input.

`history_turns` is separate: it contains at most the latest two raw sessions (`V6_ADD_HISTORY_WINDOW=2` by default). Retrieval searches the accumulated memory store, while the history window supplies recent raw text for reference resolution.

## What the SFT package changes

The original retrieved candidates are preserved in membership, order, bucket, and score. Before writing `messages[1]`, `clean_retrieval()` removes runtime UUIDs/actions and converts the memory into the training-facing shape:

```json
{
  "profile": [
    {
      "score": 0.73,
      "memory": {
        "bucket_type": "profile",
        "subject_key": "paz",
        "facts": [
          {
            "predicate_key": "identity.occupation",
            "text": "Paz is a war correspondent.",
            "source_ids": ["trace:T0001:B1"]
          }
        ]
      }
    }
  ]
}
```

The `no_vk_keep_status` shape additionally keeps `status` on each retrieved fact. `no_ksv` does not. Keys are normalized with `round2_key_clean_v1` so the retrieval input and assistant target use the same key contract.

## Files

- `semantic_snapshot.py`: byte-for-byte snapshot of the production dense retrieval implementation at package creation time. It imports `memory_system.models` and `memory_system.store`, so treat it as source reference rather than a standalone module.
- `writer_retrieval_reference.py`: runnable repository-local wrapper showing retrieval plus the exact SFT input adapter.
- `source_manifest.json`: source paths, SHA-256 values, and effective writer parameters.

Production code should import `memory_system.semantic.SemanticMemoryRetriever`; do not maintain the snapshot as a second implementation. If retrieval changes, rebuild the training input or version the serving adapter so train and inference serialization do not drift.
