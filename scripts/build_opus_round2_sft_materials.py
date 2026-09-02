from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from postprocess_round2_keys import (
    derive_predicate_key,
    derive_subject_key,
    normalize_bucket_type,
    normalize_kind,
    normalize_status,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "preference_optimization" / "datasets"
CLEAN = ROOT / "preference_optimization" / "postprocessed" / "round2_key_clean_v1"
DEFAULT_OUT = ROOT / "preference_optimization" / "training_materials" / "opus_round2_sft_field_ablation_v1"
DATASETS = ("novel_round2_516", "locomo_round2_conv3_10", "halumem_round2_user2_19")
VARIANTS = {"no_ksv": False, "no_vk_keep_status": True}
BUCKETS = {"timeline", "list", "relationship", "preference", "profile", "evidence"}
STATUSES = {"observed", "asserted", "reported", "planned", "hypothetical"}
TAG_RE = re.compile(r"\[([^=\]]+)=([^\]]*)\]")

COMMON_PROMPT = """You are a memory writer. Read the current conversation session and return atomic facts that should be written to long-term memory.

Inputs
- dataset_context explains speaker roles.
- history_turns contains at most the recent sessions used only to resolve references.
- current_turn is the only source of new facts.
- retrieved_memory_by_bucket contains related existing memory. Reuse its subject_key and predicate_key when it is the same entity and predicate.

Memory routing
- profile: stable identity, background, occupation, ability, home base, or durable goal.
- timeline: actions, outcomes, plans, attempts, ordered events, and state changes.
- preference: explicit likes, dislikes, interests, attitudes, or recurring habits.
- relationship: explicit family, friendship, partner, professional, or group relations.
- evidence: concrete residual observations, attributed claims, clues, object details, and rules.
- list: explicitly persistent sets with at least two members.

Output rules
1. Return exactly one JSON object {\"facts\":[...]} with no Markdown or extra prose.
2. Each fact is atomic, self-contained, directly supported by current_turn, and belongs to exactly one bucket.
3. subject_key is one canonical single-layer key and must not contain a dot.
4. predicate_key has exactly two layers in domain.slot form.
5. text preserves exact names, values, dates, negation, uncertainty, attribution, and observed outcomes.
6. source_ids contains one or more exact message source_id values from current_turn.
7. Do not output parent/child UUIDs, ADD/UPDATE actions, scores, anchor_time, resolved_time, or nested memory nodes. Local code validates facts, decides ADD versus UPDATE, creates runtime IDs, and materializes the graph.
8. Do not treat a plan or attempt as a completed outcome. Do not infer relationships or facts from silence.
"""

PROMPTS = {
    "no_ksv": COMMON_PROMPT + """
Target schema
{\"facts\":[{\"bucket_type\":\"one of the six buckets\",\"subject_key\":\"entity_or_topic\",\"predicate_key\":\"domain.slot\",\"text\":\"self-contained fact\",\"source_ids\":[\"current message id\"]}]}

Do not output kind, status, or validity. Express reported, planned, hypothetical, uncertain, historical, or superseded meaning directly in text when it matters.
""",
    "no_vk_keep_status": COMMON_PROMPT + """
Target schema
{\"facts\":[{\"bucket_type\":\"one of the six buckets\",\"subject_key\":\"entity_or_topic\",\"predicate_key\":\"domain.slot\",\"status\":\"observed|asserted|reported|planned|hypothetical\",\"text\":\"self-contained fact\",\"source_ids\":[\"current message id\"]}]}

Do not output kind or validity. status records epistemic/source mode: observed for narrated or directly observed outcomes, asserted for a speaker's own claim, reported for attributed second-hand claims, planned for intended future actions, and hypothetical for unrealized possibilities.
""",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = args.output_root.resolve()
    prepare_static_files(out)
    generated = [out / v / n for v in VARIANTS for n in ("train.jsonl", "validation.jsonl", "samples.jsonl", "manifest.json", "raw_conversations")]
    existing = [x for x in generated if x.exists()]
    if existing and not args.force:
        raise FileExistsError(f"Generated output exists; pass --force: {existing[0]}")
    for x in existing:
        shutil.rmtree(x) if x.is_dir() else x.unlink()

    conversations, sessions = load_conversations()
    splits = make_splits(conversations)
    rows = {v: {"train": [], "validation": []} for v in VARIANTS}
    stats = {v: {"facts": 0, "empty": 0, "facts_dropped_without_current_source": 0, "historical_source_ids_removed": 0, "datasets": defaultdict(lambda: {"records": 0, "facts": 0}), "buckets": Counter(), "statuses": Counter(), "input_chars": [], "target_chars": []} for v in VARIANTS}

    for dataset in DATASETS:
        for path in sorted((CLEAN / dataset / "records").glob("*.jsonl")):
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                candidate = record["writer_candidates"]["opus_round2"]
                if candidate.get("api_error") or candidate.get("parse_error"):
                    raise ValueError(f"Bad Opus candidate {path}:{line_no}")
                facts = candidate.get("clean_facts")
                if not isinstance(facts, list):
                    raise ValueError(f"Missing clean_facts {path}:{line_no}")
                trajectory = str(record["trajectory_id"])
                record_id = str(record["record_id"])
                conversation = conversations[(dataset, trajectory)]
                current = sessions[(dataset, trajectory, record_id)]
                writer_input = candidate.get("writer_input") or {}
                history = history_sessions(conversation, writer_input.get("history_source_ids") or [])
                split = splits[(dataset, trajectory)]
                current_source_ids = {
                    str(message.get("source_id", ""))
                    for message in current.get("messages", [])
                }
                for variant, keep_status in VARIANTS.items():
                    target_facts = []
                    dropped_without_current_source = 0
                    historical_source_ids_removed = 0
                    for fact in facts:
                        raw_source_ids = [str(value) for value in fact.get("source_ids") or []]
                        current_fact_source_ids = [
                            value for value in raw_source_ids if value in current_source_ids
                        ]
                        historical_source_ids_removed += len(raw_source_ids) - len(current_fact_source_ids)
                        if not current_fact_source_ids:
                            dropped_without_current_source += 1
                            continue
                        target_facts.append(
                            make_target_fact(fact, keep_status, current_fact_source_ids)
                        )
                    validate_target(target_facts, keep_status, record_id)
                    payload = {
                        "dataset_context": dataset_context(dataset),
                        "speaker_semantics": speaker_semantics(dataset, conversation),
                        "history_turns": [sanitize_session(s) for s in history],
                        "current_turn": sanitize_session(current),
                        "retrieved_memory_by_bucket": clean_retrieval(writer_input.get("retrieved_memory_by_bucket") or {}, dataset, keep_status),
                    }
                    target = {"facts": target_facts}
                    user = compact(payload)
                    assistant = compact(target)
                    row = {
                        "id": record_id,
                        "messages": [
                            {"role": "system", "content": PROMPTS[variant].strip()},
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": assistant},
                        ],
                        "metadata": {
                            "dataset_id": dataset,
                            "trajectory_id": trajectory,
                            "turn_index": int(record["turn_index"]),
                            "unit_id": str(record["unit_id"]),
                            "split": split,
                            "teacher_writer": "claude-opus-4-7",
                            "teacher_scheme": "round2",
                            "postprocess_version": "round2_key_clean_v1",
                            "target_variant": variant,
                            "raw_conversation_file": f"raw_conversations/{dataset}/{trajectory}.json",
                        },
                    }
                    assert "memory_points" not in user and '"questions"' not in user
                    rows[variant][split].append(row)
                    st = stats[variant]
                    st["facts"] += len(target_facts)
                    st["empty"] += int(not target_facts)
                    st["facts_dropped_without_current_source"] += dropped_without_current_source
                    st["historical_source_ids_removed"] += historical_source_ids_removed
                    st["datasets"][dataset]["records"] += 1
                    st["datasets"][dataset]["facts"] += len(target_facts)
                    st["buckets"].update(f["bucket_type"] for f in target_facts)
                    st["statuses"].update(f.get("status") for f in target_facts if f.get("status"))
                    st["input_chars"].append(len(PROMPTS[variant]) + len(user))
                    st["target_chars"].append(len(assistant))

    for variant in VARIANTS:
        root = out / variant
        write_jsonl(root / "train.jsonl", rows[variant]["train"])
        write_jsonl(root / "validation.jsonl", rows[variant]["validation"])
        samples = []
        for dataset in DATASETS:
            samples += [r for r in rows[variant]["train"] + rows[variant]["validation"] if r["metadata"]["dataset_id"] == dataset][:2]
        write_jsonl(root / "samples.jsonl", samples)
        copy_conversations(root / "raw_conversations", conversations)
        write_json(root / "manifest.json", manifest(variant, rows[variant], stats[variant], splits))
        print(f"{variant}: train={len(rows[variant]['train'])}, validation={len(rows[variant]['validation'])}, facts={stats[variant]['facts']}")


def load_conversations():
    conversations, sessions = {}, {}
    for dataset in DATASETS:
        for path in sorted((SOURCE / dataset / "conversations").glob("*.json")):
            conv = json.loads(path.read_text(encoding="utf-8"))
            trajectory = str(conv["trajectory_id"])
            conversations[(dataset, trajectory)] = conv
            for session in conv.get("sessions", []):
                sessions[(dataset, trajectory, str(session["record_id"]))] = session
    return conversations, sessions


def make_splits(conversations):
    grouped = defaultdict(list)
    for dataset, trajectory in conversations:
        grouped[dataset].append(trajectory)
    result = {}
    for dataset, values in grouped.items():
        ranked = sorted(values, key=lambda x: hashlib.sha256(f"{dataset}:{x}".encode()).hexdigest())
        held_out = set(ranked[:max(1, round(len(ranked) * 0.1))])
        for trajectory in values:
            result[(dataset, trajectory)] = "validation" if trajectory in held_out else "train"
    return result


def history_sessions(conversation, source_ids):
    requested, found, result = {str(x) for x in source_ids}, set(), []
    for session in conversation.get("sessions", []):
        ids = {str(m.get("source_id")) for m in session.get("messages", [])}
        if requested & ids:
            result.append(session)
            found |= requested & ids
    if requested - found:
        raise ValueError(f"Missing history IDs: {sorted(requested - found)[:5]}")
    return result


def sanitize_session(session):
    metadata = session.get("metadata") or {}
    safe_meta = {k: metadata[k] for k in ("date_time", "start_time", "end_time", "story_session_index") if metadata.get(k) is not None}
    return {
        "unit_id": str(session.get("unit_id", "")),
        "unit_type": str(session.get("unit_type", "session")),
        "messages": [{"source_id": str(m.get("source_id", "")), "speaker": str(m.get("speaker", "")), "text": str(m.get("text", "")), "metadata": m.get("metadata") or {}} for m in session.get("messages", [])],
        "metadata": safe_meta,
    }


def dataset_context(dataset):
    if dataset.startswith("novel"):
        return "Interactive-fiction transcript. speakerA is player-side input; speakerB is the narrative engine, not a character. Second-person narration refers to the player-controlled protagonist unless the story establishes a named identity. Separate attempted choices from outcomes narrated by speakerB."
    if dataset.startswith("locomo"):
        return "Long-running conversation between two named people. Store durable personal facts, events, relationships, preferences, plans, and explicit changes supported by the text."
    return "Long-running user-assistant conversation. Store facts about the user and explicitly named people or events; assistant acknowledgements are not independent evidence."


def speaker_semantics(dataset, conversation):
    if dataset.startswith("novel"):
        return {"speakerA": "player-side input", "speakerB": "narrative engine"}
    return {"speaker_a": conversation.get("speaker_a"), "speaker_b": conversation.get("speaker_b")}


def make_target_fact(fact, keep_status, source_ids):
    out = {"bucket_type": str(fact.get("bucket_type", "")), "subject_key": str(fact.get("subject_key", "")), "predicate_key": str(fact.get("predicate_key", ""))}
    if keep_status:
        out["status"] = str(fact.get("status", "observed"))
    out["text"] = str(fact.get("text", ""))
    out["source_ids"] = source_ids
    return out


def validate_target(facts, keep_status, record_id):
    expected = {"bucket_type", "subject_key", "predicate_key", "text", "source_ids"} | ({"status"} if keep_status else set())
    for fact in facts:
        if set(fact) != expected or fact["bucket_type"] not in BUCKETS:
            raise ValueError(f"Bad target fields/bucket in {record_id}: {fact}")
        if not fact["subject_key"] or "." in fact["subject_key"] or fact["predicate_key"].count(".") != 1:
            raise ValueError(f"Bad key in {record_id}: {fact}")
        if not fact["text"] or not fact["source_ids"]:
            raise ValueError(f"Empty text/source_ids in {record_id}")
        if keep_status and fact["status"] not in STATUSES:
            raise ValueError(f"Bad status in {record_id}: {fact['status']}")


def clean_retrieval(retrieved, dataset, keep_status):
    result = {b: [] for b in sorted(BUCKETS)}
    for outer_bucket, candidates in retrieved.items():
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            memory = (candidate.get("memory") or {}) if isinstance(candidate, dict) else {}
            data = memory.get("data") if isinstance(memory, dict) else {}
            data = data if isinstance(data, dict) else {}
            bucket = normalize_bucket_type(str(data.get("bucket_type", outer_bucket)))
            bucket_key = str(data.get("bucket_key", ""))
            cleaned, subject = [], ""
            for child in data.get("content") or []:
                if not isinstance(child, dict):
                    continue
                tags, text = parse_tagged(str(child.get("text", "")))
                raw_fact_key = tags.get("fact_key", "")
                kind = normalize_kind(tags.get("kind", ""), bucket, text)
                status = normalize_status(tags.get("status", ""), kind, text)
                child_subject, _ = derive_subject_key(bucket_key, raw_fact_key, text, dataset)
                predicate, _ = derive_predicate_key(raw_fact_key=raw_fact_key, raw_bucket_key=bucket_key, subject_key=child_subject, bucket_type=bucket, kind=kind, text=text)
                subject = subject or child_subject
                item = {"predicate_key": predicate}
                if keep_status:
                    item["status"] = status
                item.update({"text": text, "source_ids": [str(x) for x in child.get("source_ids") or []]})
                cleaned.append(item)
            if cleaned:
                result[bucket].append({"score": candidate.get("score"), "memory": {"bucket_type": bucket, "subject_key": subject or "unknown_subject", "facts": cleaned}})
    return result


def parse_tagged(value):
    tags = {k.strip(): v.strip() for k, v in TAG_RE.findall(value)}
    text = value.split("::", 1)[1].strip() if "::" in value else TAG_RE.sub("", value).strip()
    return tags, text


def manifest(variant, rows, stats, splits):
    trajectories = defaultdict(lambda: {"train": [], "validation": []})
    for (dataset, trajectory), split in splits.items():
        trajectories[dataset][split].append(trajectory)
    return {
        "version": "opus_round2_sft_field_ablation_v1",
        "variant": variant,
        "teacher": {"writer": "claude-opus-4-7", "scheme": "round2"},
        "postprocess_version": "round2_key_clean_v1",
        "prompt_sha256": hashlib.sha256(PROMPTS[variant].strip().encode()).hexdigest(),
        "files": {"train": {"path": "train.jsonl", "records": len(rows["train"])}, "validation": {"path": "validation.jsonl", "records": len(rows["validation"])}, "raw_conversations": "raw_conversations/<dataset_id>/<trajectory_id>.json"},
        "trajectory_split": {d: {s: sorted(v) for s, v in by_split.items()} for d, by_split in trajectories.items()},
        "stats": {"records": len(rows["train"]) + len(rows["validation"]), "facts": stats["facts"], "empty_targets": stats["empty"], "facts_dropped_without_current_source": stats["facts_dropped_without_current_source"], "historical_source_ids_removed": stats["historical_source_ids_removed"], "by_dataset": dict(stats["datasets"]), "bucket_counts": dict(stats["buckets"]), "status_counts": dict(stats["statuses"]), "input_chars": distribution(stats["input_chars"]), "target_chars": distribution(stats["target_chars"])},
        "input_policy": {"history": "sessions named by teacher history_source_ids", "retrieved_memory": "runtime ids/actions removed and keys normalized", "excluded_annotations": ["memory_points", "questions", "gold answers"]},
    }


def distribution(values):
    values = sorted(values)
    if not values:
        return {"min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    at = lambda q: values[min(len(values) - 1, round((len(values) - 1) * q))]
    return {"min": values[0], "p50": at(.5), "p90": at(.9), "p95": at(.95), "p99": at(.99), "max": values[-1]}


def copy_conversations(destination, conversations):
    for (dataset, trajectory), conversation in conversations.items():
        write_json(destination / dataset / f"{trajectory}.json", conversation)


def prepare_static_files(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(ROOT_README, encoding="utf-8")
    for variant, keep_status in VARIANTS.items():
        root = out / variant
        root.mkdir(parents=True, exist_ok=True)
        (root / "prompt.txt").write_text(PROMPTS[variant].strip() + "\n", encoding="utf-8")
        (root / "README.md").write_text(variant_readme(variant, keep_status), encoding="utf-8")
        write_json(root / "target_schema.json", target_schema(keep_status))


def target_schema(keep_status):
    props = {"bucket_type": {"enum": sorted(BUCKETS)}, "subject_key": {"type": "string", "minLength": 1, "pattern": "^[^.]+$"}, "predicate_key": {"type": "string", "pattern": "^[^.]+\\.[^.]+$"}, "text": {"type": "string", "minLength": 1}, "source_ids": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}}
    required = ["bucket_type", "subject_key", "predicate_key"]
    if keep_status:
        props["status"] = {"enum": sorted(STATUSES)}
        required.append("status")
    required += ["text", "source_ids"]
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "required": ["facts"], "additionalProperties": False, "properties": {"facts": {"type": "array", "items": {"type": "object", "required": required, "additionalProperties": False, "properties": props}}}}


def variant_readme(variant, keep_status):
    fields = "bucket_type, subject_key, predicate_key, status, text, source_ids" if keep_status else "bucket_type, subject_key, predicate_key, text, source_ids"
    removed = "kind and validity" if keep_status else "kind, status, and validity"
    return f"""# {variant}\n\nThis is a chat-SFT export distilled from the Opus Round2 writer. The assistant target is JSON and contains only: `{fields}`. It deliberately removes {removed}, runtime UUIDs, ADD/UPDATE actions, scores, and graph nodes.\n\nFiles:\n- `train.jsonl` and `validation.jsonl`: standard `messages` rows; split by trajectory, never by turn.\n- `prompt.txt`: exact system prompt embedded in every row.\n- `target_schema.json`: strict assistant-output schema.\n- `raw_conversations/`: complete immutable source conversations for audit. These may contain dataset annotations; never pass the files wholesale to the model.\n- `samples.jsonl`: two examples per source dataset.\n- `manifest.json`: provenance, split IDs, counts, and character-length distribution.\n\nThe loss must be applied only to `messages[2]` (assistant). `messages[1]` is a compact JSON input containing sanitized raw history/current turns and sanitized retrieved memory. Empty `facts` is a valid target. Local runtime code, not the model, must validate source IDs, decide ADD versus UPDATE from `(bucket_type, subject_key, predicate_key)`, allocate UUIDs, merge sources, materialize parent/child nodes, and embed/index the result.\n"""


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(compact(row) + "\n")


ROOT_README = """# Opus Round2 SFT field-ablation materials

This directory contains two parallel chat-SFT datasets built from the same 1,995 Opus Round2 sessions and the same conservatively normalized keys. Run them as two separate experiments with the same base model, seed, sampler, sequence policy, and optimization settings:

| Variant | Assistant fact fields | Removed fields |
| --- | --- | --- |
| `no_ksv` | bucket_type, subject_key, predicate_key, text, source_ids | kind, status, validity |
| `no_vk_keep_status` | bucket_type, subject_key, predicate_key, status, text, source_ids | kind, validity |

Each version contains 1,770 training sessions and 225 validation sessions, split by complete trajectory. After provenance cleanup each has 27,953 target facts. The two target sets are exactly identical after removing `status` from `no_vk_keep_status`, so score differences isolate the value of status rather than different teacher content.

## What the model learns

The model receives one current session, the bounded history used by the original writer, and related retrieved memory. It emits a flat `facts` array. It chooses the six-bucket owner, a one-layer `subject_key`, a two-layer `predicate_key`, self-contained text, exact current source IDs, and optionally status.

The model does **not** decide ADD versus UPDATE and does not output parent/child nodes. Runtime code owns graph management.

Target examples:

```json
{"facts":[{"bucket_type":"profile","subject_key":"paz","predicate_key":"identity.occupation","text":"Paz is a war correspondent.","source_ids":["trace:T0001:B1"]}]}
```

```json
{"facts":[{"bucket_type":"evidence","subject_key":"roying","predicate_key":"evidence.claim","status":"reported","text":"Ro Ying said the Dark Street was dangerous.","source_ids":["trace:T0002:B1"]}]}
```

The first is `no_ksv`; the second illustrates the extra `status` field in `no_vk_keep_status`.

## JSONL record contract

Every line contains `id`, `messages`, and `metadata`. `messages` is `[system, user, assistant]`; the user and assistant contents are JSON strings. The user JSON has `dataset_context`, `speaker_semantics`, `history_turns`, `current_turn`, and `retrieved_memory_by_bucket`. The assistant JSON must match `target_schema.json`.

For ordinary chat-SFT, pass `messages` directly to the tokenizer's chat template. Parse `messages[1].content` only for validation or custom context reduction.

## Required training-code changes

1. Add a JSONL loader that reads `messages` without converting it into instruction/output columns or reserializing the JSON strings.
2. Apply the base model's native chat template. For Qwen set `enable_thinking=False` when supported; these targets contain no reasoning channel.
3. Mask all system and user tokens. Compute cross-entropy only on the assistant response (`train_on_inputs=false` or equivalent).
4. Add one EOS after the assistant response. Mask padding tokens and do not add another answer prefix.
5. Keep the supplied trajectory-level split. Never move turns from a validation trajectory into train.
6. Validate assistant JSON against the variant's `target_schema.json` during data preflight and inference evaluation.
7. Assert every target `source_id` exists in `current_turn.messages`. Empty `facts` is a valid target.
8. Run the variants separately for a clean ablation. Do not concatenate them unless an explicit task token is added, because identical inputs otherwise have two output schemas.

Typical label construction:

```python
prompt_ids = tokenizer.apply_chat_template(
    row["messages"][:2], tokenize=True, add_generation_prompt=True,
    enable_thinking=False,
)
full_ids = tokenizer.apply_chat_template(
    row["messages"], tokenize=True, add_generation_prompt=False,
    enable_thinking=False,
)
assert full_ids[: len(prompt_ids)] == prompt_ids
labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
```

Some tokenizer versions do not accept `enable_thinking`; omit it only after verifying that the rendered template does not insert a thinking block.

## Sequence-length policy

Measure rendered lengths with the exact target tokenizer before selecting `max_seq_length`. Manifest lengths are characters, not tokens: p95 input is about 85k characters for `no_ksv` and 87k for `no_vk_keep_status`; maxima are about 143k and 149k. Some rows may exceed a 32k-token context.

Never truncate assistant JSON. If a row is too long: remove lowest-score retrieved memories first, then the oldest history session, and finally drop/report the row if still too long. Never crop `current_turn` or the target, because that invalidates source IDs or JSON.

## How `retrieved_memory_by_bucket` is built

This is retrieved context, not the complete memory history. The current session's message texts are newline-joined into one dense query. Every accumulated parent memory is embedded as its bucket/key plus child texts; cosine candidates scoring at least `0.6` are grouped by bucket, sorted descending, and truncated to Top-5 **per bucket**. The separate `history_turns` field contains at most two recent raw sessions.

See `retrieval_reference/README.md` for the full data contract, `semantic_snapshot.py` for the exact production implementation snapshot, and `writer_retrieval_reference.py` for runnable retrieval plus SFT serialization. The historical embedding model was configured at runtime but was not persisted in the candidate archive; existing candidate membership/order/scores are preserved in the JSONL.

## Serving/runtime changes

After decoding and schema validation, runtime code must:

1. reject source IDs absent from the current session;
2. match `(bucket_type, subject_key, predicate_key)` against the store;
3. choose ADD for a new key and UPDATE for an existing key;
4. merge historical and new source IDs locally;
5. allocate UUIDs and materialize parent/child nodes;
6. derive any time/validity metadata locally, then embed and index memory.

Do not require the model to output UUIDs, actions, graph wrappers, `kind`, or `validity`.

## Provenance cleanup performed

The source archive had 28,390 Opus facts; this export keeps 27,953. It removes 437 facts with no current-turn source ID and strips 511 historical source-ID occurrences echoed during UPDATE. Runtime IDs/actions are removed from retrieved input, K/S/V tags follow the selected variant, and keys use `round2_key_clean_v1`.

## Data provenance and limitations

Targets are Opus teacher outputs, not human gold. They retain over-writing, redundancy, inconsistent entity aliases, and occasional unsupported interpretations. Key normalization is heuristic and does not solve Paz/帕兹/player coreference. Use this as an initial SFT/field-ablation corpus, then filter it with human or preference judgments before treating it as final gold.

Complete raw conversations are included for audit. HaluMem raw metadata contains label-like `memory_points`. SFT user messages remove `memory_points`, questions, and gold answers. Training code must consume `messages`; never construct prompts by dumping files from `raw_conversations/`.

Rebuild deterministically with:

```bash
python3 scripts/build_opus_round2_sft_materials.py --force
```
"""

if __name__ == "__main__":
    main()
