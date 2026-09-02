# Opus Round2 SFT - code-agent checklist

This checklist is the implementation contract for training a non-thinking Qwen memory writer from the prepared Opus Round2 chat-SFT data. The model learns **flat memory facts only**. Graph operations and storage management remain runtime code.

## 0. Freeze the experiment choice before coding

Choose exactly one source-policy package and one target-field variant for each training run. Do not concatenate variants that give the same input incompatible target schemas unless an explicit task/variant token is added.

### Source-policy packages

- `opus_round2_sft_field_ablation_v1/`: current-turn-only supervision. Keeps 27,953 facts; removes 437 teacher facts without current-turn evidence and strips 511 historical source-ID occurrences.
- `opus_round2_sft_preserve_teacher_sources_v1/`: lossless teacher supervision. Keeps all 28,390 Opus facts and all 43,979 teacher-emitted source-ID occurrences, including historical IDs and four malformed novel UUID source IDs retained for audit.

### Target-field variants

- `no_ksv/`: output fields are `bucket_type, subject_key, predicate_key, text, source_ids`.
- `no_vk_keep_status/`: the same fields plus `status`.

Required run metadata:

- [ ] Record package name, variant, manifest SHA-256, base model, tokenizer revision, seed and git commit.
- [ ] Train the two variants as separate experiments unless the user explicitly requests a conditioned multi-schema model.
- [ ] Never silently mix current-turn-only and preserve-teacher source policies.

## 1. Use the provided split and files

Each selected variant contains:

- `train.jsonl`
- `validation.jsonl`
- `prompt.txt`
- `target_schema.json`
- `manifest.json`
- `samples.jsonl`
- `raw_conversations/` for audit only

Split contract:

- [ ] Read `train.jsonl` for optimization and `validation.jsonl` for validation.
- [ ] Do not create a new row-level random split.
- [ ] Do not move rows across splits.
- [ ] Confirm train and validation `trajectory_id` sets are disjoint.
- [ ] Do not train from `samples.jsonl`; it is only a human-readable sample.
- [ ] Do not ingest `raw_conversations/` into prompts. Those files may contain dataset annotations and exist only for provenance/audit.

Current package totals are 1,995 session rows from 47 trajectories: 1,770 train rows and 225 validation rows.

## 2. Exact row schema

Every JSONL line is one independent chat-SFT example:

```json
{
  "id": "stable row id",
  "messages": [
    {"role": "system", "content": "memory-writer system prompt"},
    {"role": "user", "content": "JSON string containing writer input"},
    {"role": "assistant", "content": "JSON string containing target facts"}
  ],
  "metadata": {
    "dataset_id": "...",
    "trajectory_id": "...",
    "turn_index": 1,
    "unit_id": "...",
    "split": "train|validation"
  }
}
```

Loader requirements:

- [ ] Require exactly three messages in the order `system, user, assistant`.
- [ ] Require every `content` value to be a string.
- [ ] Parse user and assistant content during validation, but preserve the original strings for tokenization/training.
- [ ] Treat `metadata` as logging/sampling metadata only; never include it in model input or loss.
- [ ] Reject malformed rows instead of silently repairing them inside the dataloader.

## 3. What the model receives as input

After parsing `messages[1].content`, the user JSON contains exactly these logical inputs:

```json
{
  "dataset_context": "dataset/task context",
  "speaker_semantics": "speaker-role explanation",
  "history_turns": [],
  "current_turn": {},
  "retrieved_memory_by_bucket": {
    "profile": [],
    "timeline": [],
    "preference": [],
    "relationship": [],
    "evidence": [],
    "list": []
  }
}
```

Input meaning:

- `dataset_context`: tells the writer whether this is ordinary dialogue or interactive fiction.
- `speaker_semantics`: defines speaker attribution; important for the novel data.
- `history_turns`: at most two recent raw sessions, used for reference resolution only.
- `current_turn`: the only source of new facts.
- `retrieved_memory_by_bucket`: already-selected historical parent memories from the teacher trajectory.

Retrieval is already materialized in every SFT row:

- 5,233 retrieved parent candidates across 1,995 sessions.
- Cosine threshold was `0.6`.
- Maximum Top-5 parents per bucket.
- Candidates in each bucket are already score-descending.

Training-time rules:

- [ ] Do not call an embedding model from the SFT dataloader.
- [ ] Do not redo retrieval or change candidate order.
- [ ] Do not replace the fixed candidates with all historical memories.
- [ ] Do not add QA questions, gold answers, QA evidence, HaluMem `memory_points` or `persona_info`.
- [ ] Do not feed the entire raw conversation file.
- [ ] Keep `history_turns`, `current_turn` and retrieved memories structurally distinct.

Important limitation: these retrieval candidates come from the accumulated **Opus teacher store**. During deployment, Qwen will retrieve from its own accumulated store, which may cause rollout distribution shift. Do not describe this dataset as student-rollout training.

## 4. Exact assistant target

The assistant output is always one JSON object:

```json
{"facts": [...]}
```

An empty target is valid:

```json
{"facts": []}
```

### `no_ksv` fact

```json
{
  "bucket_type": "profile",
  "subject_key": "Paz",
  "predicate_key": "identity.name",
  "text": "Paz is a war correspondent.",
  "source_ids": ["current-message-id"]
}
```

Allowed and required fields:

- `bucket_type`: exactly one of `evidence, list, preference, profile, relationship, timeline`.
- `subject_key`: non-empty, exactly one layer, no dot: regex `^[^.]+$`.
- `predicate_key`: exactly two non-empty layers: regex `^[^.]+\\.[^.]+$`.
- `text`: non-empty, atomic and self-contained.
- `source_ids`: non-empty string array.

### `no_vk_keep_status` fact

The same fact also requires `status`. Use the selected variant's `target_schema.json` as the authority for its allowed values and fields.

Output restrictions for both variants:

- [ ] Output JSON only: no Markdown, commentary, chain of thought or code fence.
- [ ] Do not output parent UUID, child UUID or nested graph nodes.
- [ ] Do not output `ADD`, `UPDATE` or runtime `action`.
- [ ] Do not output retrieval score, `anchor_time` or `resolved_time`.
- [ ] Do not output `kind` or `validity`.
- [ ] In `no_ksv`, do not output `status`.
- [ ] Reject extra fact fields through `additionalProperties: false`.
- [ ] Preserve names, dates, negation, uncertainty, attribution and attempt/outcome distinctions in `text`.

Source-ID policy:

- In `opus_round2_sft_field_ablation_v1`, every target source ID must occur in `current_turn`.
- In `opus_round2_sft_preserve_teacher_sources_v1`, targets may retain historical teacher source IDs. The validator/runtime must use the package's declared policy rather than enforcing current-turn-only globally.

## 5. Chat template and loss masking

For Qwen:

- [ ] Use the base model's native tokenizer and native chat template.
- [ ] Configure non-thinking behavior; inference must use `enable_thinking=False`.
- [ ] Do not prepend an Alpaca-style `Instruction/Input/Response` template.
- [ ] Do not add a second copy of `prompt.txt`; it is already `messages[0].content`.
- [ ] Do not generate or train hidden `<think>` content.
- [ ] Include the assistant end-of-message/EOS boundary correctly.

Loss contract:

- [ ] Compute loss only on the assistant response tokens in `messages[2].content` and its required terminating token.
- [ ] Set system tokens, user tokens and assistant-role prefix tokens to label `-100` unless the framework's native assistant mask intentionally includes the role boundary.
- [ ] Verify the assistant mask by decoding labeled tokens from at least 20 rows; it must reconstruct the target JSON and nothing from the input.
- [ ] Ensure each batch has at least one supervised token.
- [ ] If packing examples, preserve per-example EOS boundaries and assistant masks; do not leak loss across packed prompts.

Suggested implementation pattern:

```python
row = json.loads(line)
messages = row["messages"]

# Prefer the tokenizer/framework's native assistant-token mask.
encoded = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False,
    return_dict=True,
    return_assistant_tokens_mask=True,
)
labels = [
    token_id if is_assistant else -100
    for token_id, is_assistant in zip(
        encoded["input_ids"], encoded["assistant_masks"]
    )
]
```

If the tokenizer does not return a trustworthy assistant mask, construct and unit-test prefix/full token alignment. Do not guess a delimiter string and mask by substring without tests.

## 6. Long-context and truncation policy

These rows are long. Character counts are not token counts, but the observed input character distribution is approximately:

- p95: 85k-87k characters.
- maximum: 143k-149k characters.

Before choosing `max_seq_length`:

- [ ] Tokenize every train and validation row with the exact target tokenizer/chat template.
- [ ] Report min, p50, p90, p95, p99 and max for prompt, assistant target and full sequence separately.
- [ ] Report the number and percentage exceeding the configured context length.
- [ ] Confirm the selected Qwen checkpoint actually supports the configured context length.

Hard truncation rules:

- [ ] Never right-truncate assistant JSON.
- [ ] Never produce a partial JSON target.
- [ ] Never remove `current_turn` or current source IDs.
- [ ] Do not silently truncate rows.
- [ ] Prefer filtering an overlength row, with an auditable report, over corrupting its target.
- [ ] If structured input truncation is required, define one deterministic policy and use the same policy at inference: remove oldest `history_turns` first, then lowest-score retrieved parents. Keep `current_turn` and the full assistant target.
- [ ] Record every filtered/truncated row ID and reason.

## 7. Runtime responsibilities are not SFT targets

The trained model outputs flat facts only. After generation, application code must:

1. parse and validate JSON against the selected `target_schema.json`;
2. validate `source_ids` under the selected source policy;
3. use `(bucket_type, subject_key, predicate_key)` to match existing memory;
4. choose ADD for a new key and UPDATE for an existing key;
5. allocate parent/child UUIDs;
6. merge historical and current source IDs;
7. materialize parent-child graph nodes;
8. derive optional time metadata;
9. embed and index the resulting memory.

- [ ] Do not teach the model to emit these runtime fields merely because the serving code expects them.
- [ ] Add an explicit adapter between generated flat facts and the existing memory-store API.
- [ ] Keep model-output validation separate from graph mutation; invalid JSON must not partially mutate the store.

## 8. Preflight assertions before training

The training code must produce a machine-readable validation report proving:

- [ ] Every JSONL line parses.
- [ ] Every row has unique `id`.
- [ ] Roles/order are exactly `system,user,assistant`.
- [ ] User and assistant contents parse as JSON where expected.
- [ ] Every assistant target passes the selected JSON Schema.
- [ ] Every bucket is valid.
- [ ] Every `subject_key` and `predicate_key` passes its regex.
- [ ] Every fact has non-empty `text` and `source_ids`.
- [ ] Source-ID validation follows the selected package policy.
- [ ] Train/validation trajectory sets are disjoint.
- [ ] No QA/gold/`memory_points` fields were introduced into model input.
- [ ] No assistant target is truncated after tokenization.
- [ ] Assistant-token masks decode to target JSON only.
- [ ] Empty-facts examples survive the loader and batching path.
- [ ] A fixed sample produces deterministic token IDs across two loader runs.

## 9. Validation and generation metrics

Do not report only training loss. At minimum report on `validation.jsonl`:

- exact JSON parse rate;
- JSON Schema pass rate;
- extra/missing-field rate;
- bucket validity rate;
- subject/predicate key-format pass rate;
- source-ID validity rate;
- empty-output rate;
- average and p95 fact count;
- exact-match and fact-level precision/recall where practical;
- downstream QA score after runtime materialization for the held-out evaluation subsets.

Generation for validation/inference:

- `enable_thinking=False`;
- deterministic or near-deterministic decoding (`temperature=0` when supported);
- enough output tokens to finish the entire JSON;
- reject and separately count `finish_reason=length`;
- no Markdown stripping as a substitute for measuring format failures.

## 10. Required handoff from the SFT code agent

The agent should deliver:

- [ ] exact dataset package/variant path used;
- [ ] data-validation report;
- [ ] tokenizer length-distribution report;
- [ ] explicit truncation/filter report;
- [ ] training config and launch command;
- [ ] assistant-loss-mask unit tests;
- [ ] one decoded training batch showing inputs, labels and masks without sensitive raw dumps;
- [ ] validation generation report with JSON/schema metrics;
- [ ] checkpoint and tokenizer/chat-template artifacts;
- [ ] inference script that accepts the same five user input fields;
- [ ] runtime adapter from flat facts to ADD/UPDATE graph operations;
- [ ] reproducibility metadata: seed, package manifest hash, model/tokenizer revision and code commit.

Training is accepted only when the code agent can demonstrate this end-to-end contract:

```text
fixed chat input
  -> Qwen non-thinking generation
  -> complete schema-valid {"facts": [...]}
  -> runtime key matching and ADD/UPDATE
  -> valid parent-child memory store
  -> downstream retrieval/QA
```
