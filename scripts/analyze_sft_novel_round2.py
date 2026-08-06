from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


TAG_RE = re.compile(
    r"^\[fact_key=(?P<fact_key>[^\]]+)\]\s+"
    r"\[kind=(?P<kind>[^\]]+)\]\s+"
    r"\[status=(?P<status>[^\]]+)\]\s+"
    r"\[validity=(?P<validity>[^\]]+)\]\s+::\s*(?P<text>.*)$",
    re.DOTALL,
)
CJK_RE = re.compile(r"[\u3400-\u9fff]")
SPEAKER_LABEL_RE = re.compile(r"\bspeaker[AB]\b", re.IGNORECASE)
VAGUE_RELATION_RE = re.compile(
    r"\b(implied|significant to|seems|appears to be|suggests)\b|"
    r"暗示.{0,8}(关系|重要)|似乎.{0,8}(关系|朋友|亲密)",
    re.IGNORECASE,
)
WEAK_RELATION_RE = re.compile(
    r"有过接触|短暂.{0,4}(交流|互动)|表现出|某种联系|有关系|关系复杂|询问|提到|"
    r"knows|interacts with|brief interaction|expresses sympathy|significant",
    re.IGNORECASE,
)
DECORATIVE_DETAIL_RE = re.compile(
    r"头发|双马尾|穿着|外套|裙|银饰|眼睛|瞳孔|嘴角|目光|手指|呼吸|肩膀|睫毛|"
    r"hair|wears|eyes|gaze|finger|breath",
    re.IGNORECASE,
)
ALIAS_GROUPS = {
    "protagonist": {"paz", "帕兹", "你", "玩家", "player", "player_protagonist", "player.protagonist", "主角"},
    "karina": {"karina", "卡琳娜"},
    "mint": {"mint", "minte", "minter", "敏特"},
    "roeing": {"roe", "roeying", "ro ying", "ro_ying", "罗英"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze interactive-novel Round 2 stores.")
    parser.add_argument("--root", type=Path, default=Path("outputs/sft_novel_round2"))
    args = parser.parse_args()
    report = analyze(args.root)
    output = args.root / "analysis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))


def analyze(root: Path) -> dict[str, Any]:
    run_summaries = json.loads((root / "summary.json").read_text(encoding="utf-8"))["runs"]
    rows = []
    total_bucket_children: Counter[str] = Counter()
    total_kinds: Counter[str] = Counter()
    total_statuses: Counter[str] = Counter()
    total_validities: Counter[str] = Counter()
    total_source_roles: Counter[str] = Counter()
    samples: dict[str, list[dict[str, str]]] = {}
    aggregate_flags: Counter[str] = Counter()

    for summary in run_summaries:
        traj_id = summary["trajectory_id"]
        store = json.loads((root / traj_id / "final_store.json").read_text(encoding="utf-8"))
        sources = store.get("sources", {})
        bucket_children: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        statuses: Counter[str] = Counter()
        validities: Counter[str] = Counter()
        source_roles: Counter[str] = Counter()
        normalized_texts: Counter[str] = Counter()
        flags: Counter[str] = Counter()
        source_ref_count = 0
        child_count = 0
        parent_keys: set[str] = set()

        for parent in store.get("memories", []):
            bucket = str(parent.get("data", {}).get("bucket_type", ""))
            bucket_key = str(parent.get("data", {}).get("bucket_key", ""))
            parent_keys.add(bucket_key)
            if SPEAKER_LABEL_RE.search(bucket_key):
                flags["speaker_label_key_leak"] += 1
            for child in parent.get("data", {}).get("content", []):
                child_count += 1
                bucket_children[bucket] += 1
                raw_text = str(child.get("text", ""))
                match = TAG_RE.match(raw_text)
                if not match:
                    flags["malformed_child_tag"] += 1
                    semantic_text = raw_text
                else:
                    fields = match.groupdict()
                    kinds[fields["kind"]] += 1
                    statuses[fields["status"]] += 1
                    validities[fields["validity"]] += 1
                    semantic_text = fields["text"]
                normalized_texts[re.sub(r"\s+", " ", semantic_text).strip().casefold()] += 1
                if not CJK_RE.search(semantic_text):
                    flags["non_cjk_child"] += 1
                if SPEAKER_LABEL_RE.search(semantic_text):
                    flags["speaker_label_leak"] += 1
                if match and SPEAKER_LABEL_RE.search(match.group("fact_key")):
                    flags["speaker_label_key_leak"] += 1
                if "As of -1" in semantic_text or "On -1" in semantic_text:
                    flags["negative_sentinel_time"] += 1
                if bucket == "relationship" and VAGUE_RELATION_RE.search(semantic_text):
                    flags["vague_relationship_wording"] += 1
                if bucket == "relationship" and WEAK_RELATION_RE.search(semantic_text):
                    flags["weak_relationship_heuristic"] += 1
                if DECORATIVE_DETAIL_RE.search(semantic_text):
                    flags["appearance_or_body_detail_heuristic"] += 1
                source_ids = [str(value) for value in child.get("source_ids", [])]
                source_ref_count += len(source_ids)
                roles = {str(sources.get(source_id, {}).get("role", "missing")) for source_id in source_ids}
                if not roles:
                    source_roles["none"] += 1
                elif roles == {"speakerA"}:
                    source_roles["speakerA_only"] += 1
                elif roles == {"speakerB"}:
                    source_roles["speakerB_only"] += 1
                elif "missing" in roles:
                    source_roles["missing"] += 1
                else:
                    source_roles["speakerA_and_speakerB"] += 1
                samples.setdefault(bucket, [])
                if len(samples[bucket]) < 4:
                    samples[bucket].append(
                        {"trajectory_id": traj_id, "bucket_key": parent["data"]["bucket_key"], "text": raw_text}
                    )

        flags["exact_semantic_duplicate"] = sum(count - 1 for count in normalized_texts.values() if count > 1)
        alias_splits = {
            name: sorted(key for key in parent_keys if key.casefold() in aliases)
            for name, aliases in ALIAS_GROUPS.items()
        }
        alias_splits = {name: keys for name, keys in alias_splits.items() if len(keys) > 1}
        flags["alias_split_groups"] = len(alias_splits)
        total_bucket_children.update(bucket_children)
        total_kinds.update(kinds)
        total_statuses.update(statuses)
        total_validities.update(validities)
        total_source_roles.update(source_roles)
        aggregate_flags.update(flags)
        input_chars = sum(len(str(source.get("text", ""))) for source in sources.values())
        rows.append(
            {
                "trajectory_id": traj_id,
                "player_id": summary.get("previous_writer_rubric", {}).get("player_id"),
                "sessions": summary["sessions"],
                "input_chars": input_chars,
                "parents": summary["parents"],
                "children": child_count,
                "children_per_session": child_count / summary["sessions"],
                "input_chars_per_child": input_chars / child_count if child_count else None,
                "children_by_bucket": dict(sorted(bucket_children.items())),
                "source_role_coverage": dict(sorted(source_roles.items())),
                "source_refs_per_child": source_ref_count / child_count if child_count else None,
                "flags": dict(sorted(flags.items())),
                "alias_splits": alias_splits,
                "elapsed_seconds": summary["elapsed_seconds"],
                "previous_writer_rubric": summary.get("previous_writer_rubric", {}),
            }
        )

    total_sessions = sum(row["sessions"] for row in rows)
    total_children = sum(row["children"] for row in rows)
    total_input_chars = sum(row["input_chars"] for row in rows)
    return {
        "scope": {
            "scheme": "refine_v2_coverage_chain_interactive_novel",
            "note": "The bundled rubric scores describe the previous writer outputs and are not Round 2 scores.",
            "trajectory_count": len(rows),
        },
        "totals": {
            "sessions": total_sessions,
            "parents": sum(row["parents"] for row in rows),
            "children": total_children,
            "children_per_session": total_children / total_sessions if total_sessions else None,
            "input_chars": total_input_chars,
            "input_chars_per_child": total_input_chars / total_children if total_children else None,
            "add_error_count": sum(int(row.get("add_error_count", 0)) for row in run_summaries),
            "children_by_bucket": dict(sorted(total_bucket_children.items())),
            "kinds": dict(sorted(total_kinds.items())),
            "statuses": dict(sorted(total_statuses.items())),
            "validities": dict(sorted(total_validities.items())),
            "source_role_coverage": dict(sorted(total_source_roles.items())),
            "bucket_percentages": {
                key: value / total_children if total_children else 0.0
                for key, value in sorted(total_bucket_children.items())
            },
            "flags": dict(sorted(aggregate_flags.items())),
        },
        "trajectories": sorted(rows, key=lambda row: row["trajectory_id"]),
        "samples_by_bucket": dict(sorted(samples.items())),
    }


if __name__ == "__main__":
    main()
