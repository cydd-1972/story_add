from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import build_opus_round2_sft_materials as base

ROOT = Path(__file__).resolve().parents[1]
SOURCE_MATERIALS = ROOT / "preference_optimization" / "training_materials" / "opus_round2_sft_field_ablation_v1"
DEFAULT_OUT = ROOT / "preference_optimization" / "training_materials" / "opus_round2_sft_preserve_teacher_sources_v1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build field ablations while preserving every teacher fact/source ID.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output_root.resolve()
    if out.exists():
        if not args.force:
            raise FileExistsError(f"{out} exists; pass --force")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    retrieval_reference = SOURCE_MATERIALS / "retrieval_reference"
    if retrieval_reference.is_dir():
        shutil.copytree(retrieval_reference, out / "retrieval_reference")

    teacher_facts = load_teacher_facts()
    summaries = {}
    for variant, keep_status in base.VARIANTS.items():
        root = out / variant
        root.mkdir(parents=True)
        prompt = preserve_prompt(variant)
        (root / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        base.write_json(root / "target_schema.json", base.target_schema(keep_status))
        shutil.copytree(SOURCE_MATERIALS / variant / "raw_conversations", root / "raw_conversations")

        summary = {
            "records": 0,
            "facts": 0,
            "source_id_occurrences": 0,
            "unresolvable_source_id_occurrences": 0,
            "unresolvable_examples": [],
            "by_dataset": defaultdict(lambda: {"records": 0, "facts": 0}),
            "bucket_counts": Counter(),
            "status_counts": Counter(),
            "input_chars": [],
            "target_chars": [],
        }
        output_rows = {}
        for split in ("train", "validation"):
            rows = []
            source_path = SOURCE_MATERIALS / variant / f"{split}.jsonl"
            for line in source_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                dataset = row["metadata"]["dataset_id"]
                facts = teacher_facts[(dataset, row["id"])]
                target_facts = [
                    base.make_target_fact(
                        fact,
                        keep_status,
                        [str(value) for value in fact.get("source_ids") or []],
                    )
                    for fact in facts
                ]
                base.validate_target(target_facts, keep_status, row["id"])
                row["messages"][0]["content"] = prompt
                row["messages"][2]["content"] = base.compact({"facts": target_facts})
                row["metadata"]["source_id_policy"] = "preserve_teacher"
                row["metadata"]["material_version"] = "opus_round2_sft_preserve_teacher_sources_v1"
                known_ids = visible_source_ids(json.loads(row["messages"][1]["content"]))
                for fact in target_facts:
                    for source_id in fact["source_ids"]:
                        summary["source_id_occurrences"] += 1
                        if source_id not in known_ids:
                            summary["unresolvable_source_id_occurrences"] += 1
                            if len(summary["unresolvable_examples"]) < 20:
                                summary["unresolvable_examples"].append(
                                    {"record_id": row["id"], "source_id": source_id}
                                )
                summary["records"] += 1
                summary["facts"] += len(target_facts)
                summary["by_dataset"][dataset]["records"] += 1
                summary["by_dataset"][dataset]["facts"] += len(target_facts)
                summary["bucket_counts"].update(fact["bucket_type"] for fact in target_facts)
                summary["status_counts"].update(
                    fact.get("status") for fact in target_facts if fact.get("status")
                )
                summary["input_chars"].append(len(prompt) + len(row["messages"][1]["content"]))
                summary["target_chars"].append(len(row["messages"][2]["content"]))
                rows.append(row)
            output_rows[split] = rows
            base.write_jsonl(root / f"{split}.jsonl", rows)

        samples = []
        for dataset in base.DATASETS:
            samples += [
                row
                for row in output_rows["train"] + output_rows["validation"]
                if row["metadata"]["dataset_id"] == dataset
            ][:2]
        base.write_jsonl(root / "samples.jsonl", samples)
        manifest = make_manifest(variant, prompt, output_rows, summary)
        base.write_json(root / "manifest.json", manifest)
        (root / "README.md").write_text(variant_readme(variant, keep_status), encoding="utf-8")
        summaries[variant] = manifest
        print(
            f"{variant}: records={summary['records']}, facts={summary['facts']}, "
            f"unresolvable_source_ids={summary['unresolvable_source_id_occurrences']}"
        )

    (out / "README.md").write_text(root_readme(summaries), encoding="utf-8")


def load_teacher_facts():
    result = {}
    for dataset in base.DATASETS:
        for path in sorted((base.CLEAN / dataset / "records").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                result[(dataset, str(record["record_id"]))] = record["writer_candidates"]["opus_round2"]["clean_facts"]
    return result


def preserve_prompt(variant: str) -> str:
    prompt = base.PROMPTS[variant].strip()
    prompt = prompt.replace(
        "current_turn is the only source of new facts.",
        "current_turn is the source of new facts. For an existing fact carried through an update, preserve its historical source IDs as well as any current supporting source IDs.",
    )
    prompt = prompt.replace(
        "Each fact is atomic, self-contained, directly supported by current_turn, and belongs to exactly one bucket.",
        "Each fact is atomic, self-contained, and belongs to exactly one bucket. New content must be supported by current_turn; an existing retrieved fact may retain historical provenance during an update.",
    )
    prompt = prompt.replace(
        "source_ids contains one or more exact message source_id values from current_turn.",
        "source_ids contains all supporting exact message source_id values emitted by the teacher, including historical IDs retained through an update.",
    )
    prompt = prompt.replace("[\"current message id\"]", "[\"supporting message id\"]")
    return prompt


def visible_source_ids(payload):
    result = set()
    for session in payload.get("history_turns", []) + [payload.get("current_turn", {})]:
        result.update(str(message.get("source_id")) for message in session.get("messages", []))

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "source_ids" and isinstance(item, list):
                    result.update(str(source_id) for source_id in item)
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(payload.get("retrieved_memory_by_bucket", {}))
    return result


def make_manifest(variant, prompt, rows, summary):
    return {
        "version": "opus_round2_sft_preserve_teacher_sources_v1",
        "variant": variant,
        "source_id_policy": "preserve_teacher",
        "teacher": {"writer": "claude-opus-4-7", "scheme": "round2"},
        "postprocess_version": "round2_key_clean_v1",
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "files": {
            "train": {"path": "train.jsonl", "records": len(rows["train"])},
            "validation": {"path": "validation.jsonl", "records": len(rows["validation"])},
            "raw_conversations": "raw_conversations/<dataset_id>/<trajectory_id>.json",
        },
        "stats": {
            "records": summary["records"],
            "facts": summary["facts"],
            "source_id_occurrences": summary["source_id_occurrences"],
            "unresolvable_source_id_occurrences": summary["unresolvable_source_id_occurrences"],
            "unresolvable_examples": summary["unresolvable_examples"],
            "by_dataset": dict(summary["by_dataset"]),
            "bucket_counts": dict(summary["bucket_counts"]),
            "status_counts": dict(summary["status_counts"]),
            "input_chars": base.distribution(summary["input_chars"]),
            "target_chars": base.distribution(summary["target_chars"]),
        },
        "comparison_to_current_only_package": {
            "facts_restored": 437,
            "historical_source_id_occurrences_restored": 511,
            "other_target_content_changes": 0,
        },
    }


def variant_readme(variant, keep_status):
    fields = "bucket_type, subject_key, predicate_key, status, text, source_ids" if keep_status else "bucket_type, subject_key, predicate_key, text, source_ids"
    return f"""# {variant} - preserved teacher provenance

The assistant target contains `{fields}`. Unlike the current-only package, this version preserves all 28,390 Opus facts and every teacher-emitted source ID. It does not drop 437 historical-only facts or strip 511 historical source-ID occurrences.

This is the appropriate archive for lossless teacher distillation and auditing. It is not fully provenance-clean: four novel source IDs contain teacher UUID typos and are preserved intentionally. Training code must not assume every source ID resolves to the visible input. See `manifest.json` for exact examples.

The remaining layout and chat-SFT integration contract match the sibling `opus_round2_sft_field_ablation_v1` package.
"""


def root_readme(summaries):
    return """# Opus Round2 SFT - preserve teacher sources

This is the requested version without the two provenance changes made in the current-only package:

- no facts are removed for lacking a current-turn source ID;
- no historical source IDs are stripped from UPDATE-like outputs.

Both field variants are included:

- `no_ksv`: kind/status/validity removed;
- `no_vk_keep_status`: kind/validity removed, status retained.

Each variant contains 1,995 sessions, 28,390 facts, 1,770 train rows, and 225 validation rows. The conversation split, cleaned keys, raw conversations, retrieved-memory cleanup, and all fact text are otherwise the same as the current-only package.

## Important limitation

There are 43,979 source-ID occurrences. Four teacher-emitted novel UUIDs do not resolve to current/history/retrieved input because Opus misspelled the trajectory UUID. They are intentionally preserved so this package remains lossless. Do not use strict source-ID resolution as a training-loader assertion for this version; treat it as an evaluation diagnostic.

Use the sibling current-only package when the desired deployed contract is "model cites current evidence; code merges history." Use this package when the desired goal is faithful Opus trajectory distillation or auditing whether the provenance cleanup changes training behavior.

## How `retrieved_memory_by_bucket` is built

It is dense retrieved context, not all historical memory: newline-joined current-session text queries the accumulated parent-memory store; cosine score must be at least `0.6`; results are sorted and limited to Top-5 per bucket. `history_turns` separately carries at most two recent raw sessions. See `retrieval_reference/README.md`, the exact `semantic_snapshot.py`, and the runnable `writer_retrieval_reference.py` adapter. Candidate membership/order/scores are preserved, but the historical runtime embedding model name was not stored in the archive.

All other training integration instructions, especially assistant-only loss, non-thinking Qwen templates, trajectory-level splits, and no target truncation, are documented in the sibling package README.

Rebuild with:

```bash
python3 scripts/build_opus_round2_sft_preserve_teacher_sources.py --force
```
"""


if __name__ == "__main__":
    main()
