from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "preference_optimization" / "datasets"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "preference_optimization" / "postprocessed" / "round2_key_clean_v1"
)

DOMAIN_WORDS = {
    "activity",
    "activities",
    "approach",
    "background",
    "behavior",
    "behaviour",
    "belief",
    "beverages",
    "career",
    "connection",
    "connections",
    "current",
    "education",
    "emotional",
    "emotion",
    "event",
    "events",
    "family",
    "finance",
    "finances",
    "food",
    "goal",
    "goals",
    "health",
    "hobbies",
    "identity",
    "interest",
    "interests",
    "job",
    "location",
    "mental",
    "motivation",
    "pet",
    "pets",
    "physical",
    "plan",
    "plans",
    "possession",
    "possessions",
    "preference",
    "preferences",
    "profile",
    "relationship",
    "relationships",
    "residence",
    "role",
    "state",
    "status",
    "trait",
    "traits",
    "travel",
    "vehicle",
    "work",
}

PERSON_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
DATE_TOKEN_RE = re.compile(
    r"^(?:\d{4}(?:[-_]\d{1,2}){0,2}|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?|\d{1,2})$",
    re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Postprocess Round 2 preference records with stable subject/predicate keys."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated dataset ids. Defaults to every dataset directory with records/.",
    )
    parser.add_argument(
        "--writers",
        default="opus_round2,gpt4o_mini_round2",
        help="Comma-separated writer ids to process when present.",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output directory.")
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    writers = [item.strip() for item in args.writers.split(",") if item.strip()]
    dataset_filter = {item.strip() for item in args.datasets.split(",") if item.strip()}

    if output_root.exists():
        if not args.force:
            raise FileExistsError(f"{output_root} exists; pass --force to rebuild")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_dirs = [
        path
        for path in sorted(input_root.iterdir())
        if path.is_dir() and (path / "records").is_dir()
    ]
    if dataset_filter:
        dataset_dirs = [path for path in dataset_dirs if path.name in dataset_filter]

    summaries: dict[str, Any] = {}
    for dataset_dir in dataset_dirs:
        summaries[dataset_dir.name] = process_dataset(dataset_dir, output_root / dataset_dir.name, writers)

    manifest = {
        "version": "round2_key_clean_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root.relative_to(PROJECT_ROOT) if input_root.is_relative_to(PROJECT_ROOT) else input_root),
        "writers": writers,
        "datasets": summaries,
        "clean_fact_contract": {
            "subject_key": "one layer, no dot; only surface normalization and obvious parent suffix removal",
            "predicate_key": "exactly two dot-separated layers: domain.slot",
            "source_fact": "raw bucket_key/fact_key/validity and related fields kept for audit",
        },
    }
    write_json(output_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def process_dataset(dataset_dir: Path, output_dir: Path, writers: list[str]) -> dict[str, Any]:
    records_out = output_dir / "records"
    reports_out = output_dir / "reports"
    samples_out = output_dir / "samples"
    records_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)
    samples_out.mkdir(parents=True, exist_ok=True)

    for name in ("manifest.json", "validation_report.json", "README.md"):
        src = dataset_dir / name
        if src.exists():
            shutil.copyfile(src, output_dir / name)
    for subdir in ("prompts", "conversations"):
        src = dataset_dir / subdir
        if src.exists():
            shutil.copytree(src, output_dir / subdir)

    summary: dict[str, Any] = {
        "records": 0,
        "writers": {writer: new_writer_stats() for writer in writers},
    }
    samples: dict[str, list[dict[str, Any]]] = {writer: [] for writer in writers}

    for record_path in sorted((dataset_dir / "records").glob("*.jsonl")):
        output_rows: list[dict[str, Any]] = []
        for line in record_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            summary["records"] += 1
            candidates = record.get("writer_candidates", {})
            for writer in writers:
                candidate = candidates.get(writer)
                if not isinstance(candidate, dict):
                    continue
                facts = candidate.get("facts") or []
                if not isinstance(facts, list):
                    facts = []
                clean_facts = []
                for index, fact in enumerate(facts):
                    if not isinstance(fact, dict):
                        continue
                    clean = clean_fact(fact, record, writer, index, dataset_dir.name)
                    clean_facts.append(clean)
                    update_writer_stats(summary["writers"][writer], fact, clean)
                    if len(samples[writer]) < 20 and should_sample(clean):
                        samples[writer].append(
                            {
                                "record_id": record.get("record_id"),
                                "unit_id": record.get("unit_id"),
                                "before": {
                                    "bucket_type": fact.get("bucket_type"),
                                    "bucket_key": fact.get("bucket_key"),
                                    "fact_key": fact.get("fact_key"),
                                    "kind": fact.get("kind"),
                                    "status": fact.get("status"),
                                    "validity": fact.get("validity"),
                                    "text": fact.get("text"),
                                },
                                "after": {
                                    "bucket_type": clean.get("bucket_type"),
                                    "subject_key": clean.get("subject_key"),
                                    "predicate_key": clean.get("predicate_key"),
                                    "kind": clean.get("kind"),
                                    "status": clean.get("status"),
                                    "text": clean.get("text"),
                                    "postprocess_flags": clean.get("postprocess_flags"),
                                },
                            }
                        )
                candidate["clean_facts"] = clean_facts
                candidate["clean_fact_count"] = len(clean_facts)
                candidate["postprocess_version"] = "round2_key_clean_v1"
            output_rows.append(record)
        write_jsonl(records_out / record_path.name, output_rows)

    finalize_summary(summary)
    write_json(reports_out / "key_clean_report.json", summary)
    write_json(samples_out / "key_clean_samples.json", samples)
    return summary


def clean_fact(
    fact: dict[str, Any],
    record: dict[str, Any],
    writer: str,
    index: int,
    dataset_id: str,
) -> dict[str, Any]:
    bucket_type = normalize_bucket_type(str(fact.get("bucket_type", "evidence")))
    kind = normalize_kind(str(fact.get("kind", "")), bucket_type, str(fact.get("text", "")))
    status = normalize_status(str(fact.get("status", "")), kind, str(fact.get("text", "")))
    raw_bucket_key = str(fact.get("bucket_key", "")).strip()
    raw_fact_key = str(fact.get("fact_key", "")).strip()
    text = str(fact.get("text", "")).strip()

    subject_key, subject_flags = derive_subject_key(raw_bucket_key, raw_fact_key, text, dataset_id)
    predicate_key, predicate_flags = derive_predicate_key(
        raw_fact_key=raw_fact_key,
        raw_bucket_key=raw_bucket_key,
        subject_key=subject_key,
        bucket_type=bucket_type,
        kind=kind,
        text=text,
    )

    source_ids = fact.get("source_ids") or fact.get("sources") or []
    if isinstance(source_ids, str):
        source_ids = [source_ids]
    source_ids = [str(item) for item in source_ids if str(item).strip()]

    flags = sorted(set(subject_flags + predicate_flags))
    clean_id = stable_clean_fact_id(record, writer, index, subject_key, predicate_key, text)
    return {
        "clean_fact_id": clean_id,
        "bucket_type": bucket_type,
        "subject_key": subject_key,
        "predicate_key": predicate_key,
        "kind": kind,
        "status": status,
        "text": text,
        "source_ids": source_ids,
        "source_fact": {
            "bucket_type": fact.get("bucket_type"),
            "bucket_key": fact.get("bucket_key"),
            "fact_key": fact.get("fact_key"),
            "kind": fact.get("kind"),
            "status": fact.get("status"),
            "validity": fact.get("validity"),
        },
        "postprocess_flags": flags,
    }


def derive_subject_key(bucket_key: str, fact_key: str, text: str, dataset_id: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    raw = bucket_key.strip() or fact_key.strip() or text[:80]
    raw = raw.replace("::", " pair ")
    raw = raw.replace("’", "'").replace("`", "'")
    raw = re.sub(r"(?i)'s\b", "", raw)
    raw = raw.strip(" .:_-")

    if "." in raw:
        first = raw.split(".", 1)[0]
        flags.append("subject_from_bucket_prefix")
    else:
        tokens = split_key_tokens(raw)
        first_tokens = subject_tokens_from_tokens(tokens, dataset_id)
        first = "_".join(first_tokens) if first_tokens else raw
        if len(first_tokens) < len(tokens):
            flags.append("subject_suffix_removed")

    subject = normalize_key_atom(first)
    if subject == "speakera":
        subject = "player_protagonist"
        flags.append("speaker_label_normalized")
    elif subject == "speakerb":
        subject = "story_event"
        flags.append("speaker_label_normalized")
    if not subject:
        subject = "unknown_subject"
        flags.append("subject_unknown")
    if "." in subject:
        subject = subject.replace(".", "_")
        flags.append("subject_dot_removed")
    return subject, flags


def subject_tokens_from_tokens(tokens: list[str], dataset_id: str) -> list[str]:
    if not tokens:
        return []
    lowered = [token.lower() for token in tokens]
    if dataset_id.startswith("locomo"):
        if lowered[0] in {"the", "a", "an"} and len(lowered) > 1:
            return [lowered[1]]
        return [lowered[0]]
    if dataset_id.startswith("novel"):
        if lowered[0] in {"the", "a", "an"} and len(lowered) > 1:
            return [lowered[1]]
        if lowered[0].isascii():
            return [lowered[0]]
        return [lowered[0]]
    if len(lowered) >= 2 and lowered[1] not in DOMAIN_WORDS and lowered[0] not in DOMAIN_WORDS:
        # HaluMem/LoCoMo person keys are usually first_last plus optional suffixes.
        if len(lowered) >= 3 and lowered[2] in PERSON_SUFFIXES:
            return lowered[:3]
        return lowered[:2]
    if lowered[0] in {"the", "a", "an"} and len(lowered) > 1:
        return [lowered[1]]
    return [lowered[0]]


def derive_predicate_key(
    *,
    raw_fact_key: str,
    raw_bucket_key: str,
    subject_key: str,
    bucket_type: str,
    kind: str,
    text: str,
) -> tuple[str, list[str]]:
    flags: list[str] = []
    raw = raw_fact_key.strip() or raw_bucket_key.strip() or kind or "fact"
    raw_norm = normalize_path(raw)
    bucket_suffix = suffix_after_subject(raw_bucket_key, subject_key)
    fact_suffix = suffix_after_subject(raw_norm, subject_key)
    candidate = fact_suffix or bucket_suffix or raw_norm
    candidate_tokens = [
        token
        for token in split_key_tokens(candidate)
        if token and not is_date_token(token) and token not in {subject_key, "current", "state"}
    ]
    mapped = predicate_alias(candidate_tokens, bucket_type, kind, text)
    if mapped:
        flags.append("predicate_alias_mapped")
        return mapped, flags

    domain = domain_for_fact(bucket_type, kind, candidate_tokens, text)
    slot_tokens = strip_domain_tokens(candidate_tokens, domain)
    if not slot_tokens:
        slot_tokens = slot_from_text(text, domain, kind)
        flags.append("predicate_slot_from_text")
    slot = normalize_key_atom("_".join(slot_tokens[:5])) or fallback_slot_for_kind(kind)
    predicate = f"{domain}.{slot}"
    if predicate.count(".") != 1:
        predicate = enforce_two_layer_predicate(predicate)
        flags.append("predicate_two_layer_enforced")
    return predicate, flags


def predicate_alias(tokens: list[str], bucket_type: str, kind: str, text: str) -> str | None:
    joined = "_".join(tokens)
    token_set = set(tokens)
    lowered_text = text.lower()
    checks = [
        ({"mental", "health"}, "health.mental_status"),
        ({"physical", "health"}, "health.physical_status"),
        ({"job", "title"}, "career.job_title"),
        ({"employment", "status"}, "career.employment_status"),
        ({"employer"}, "career.employer"),
        ({"industry"}, "career.industry"),
        ({"monthly", "income"}, "finance.monthly_income"),
        ({"savings"}, "finance.savings"),
        ({"birth", "date"}, "identity.birth_date"),
        ({"birthdate"}, "identity.birth_date"),
        ({"gender"}, "identity.gender"),
        ({"age"}, "identity.age"),
        ({"name"}, "identity.name"),
        ({"identity"}, "identity.name"),
        ({"occupation"}, "identity.occupation"),
        ({"major"}, "education.major"),
        ({"education", "level"}, "education.level"),
        ({"mbti"}, "profile.mbti"),
        ({"camera"}, "possession.camera"),
        ({"press", "card"}, "possession.press_card"),
        ({"reading"}, "preference.reading"),
        ({"reading", "preferences"}, "preference.reading"),
        ({"residence"}, "location.home"),
        ({"location"}, "location.current"),
    ]
    for required, value in checks:
        if required.issubset(token_set) or all(part in joined for part in required):
            return value
    if "mental health" in lowered_text:
        return "health.mental_status"
    if "physical health" in lowered_text:
        return "health.physical_status"
    if "job title" in lowered_text:
        return "career.job_title"
    if "full name" in lowered_text:
        return "identity.name"
    if bucket_type == "relationship" or kind == "relationship":
        if "father" in token_set or "father" in lowered_text:
            return "relationship.father"
        if "mother" in token_set or "mother" in lowered_text:
            return "relationship.mother"
        if "friend" in token_set or "friend" in lowered_text:
            return "relationship.friend"
    return None


def domain_for_fact(bucket_type: str, kind: str, tokens: list[str], text: str) -> str:
    token_set = set(tokens)
    lowered = text.lower()
    if "health" in token_set or "health" in lowered:
        return "health"
    if "injury" in token_set or "wound" in token_set or "injury" in lowered or "wound" in lowered:
        return "health"
    if token_set & {"career", "job", "employer", "employment", "industry", "work"}:
        return "career"
    if token_set & {"income", "savings", "finance", "financial"}:
        return "finance"
    if token_set & {"location", "residence", "home", "address"}:
        return "location"
    if token_set & {"possession", "possessions", "vehicle", "camera", "card"}:
        return "possession"
    if bucket_type == "preference" or kind in {"preference", "habit"}:
        return "preference"
    if bucket_type == "relationship" or kind == "relationship":
        return "relationship"
    if kind in {"event", "transition", "attempt", "plan"}:
        return kind
    if kind == "current_state":
        return "state"
    if bucket_type == "profile" or kind == "profile":
        return "profile"
    if kind == "rule":
        return "rule"
    return "evidence"


def strip_domain_tokens(tokens: list[str], domain: str) -> list[str]:
    domain_parts = set(domain.split("_") + domain.split("."))
    removable = domain_parts | {"profile", "current", "state", "status", "fact", "observation"}
    cleaned = [token for token in tokens if token not in removable and not is_date_token(token)]
    if domain == "event":
        cleaned = [token for token in cleaned if token not in {"event", "events"}]
    if domain == "plan":
        cleaned = [token for token in cleaned if token not in {"plan", "plans"}]
    if domain == "transition":
        cleaned = [token for token in cleaned if token not in {"transition", "changed", "change"}]
    return cleaned


def slot_from_text(text: str, domain: str, kind: str) -> list[str]:
    lowered = text.lower()
    if domain == "health":
        if "mental" in lowered:
            return ["mental_status"]
        if "physical" in lowered:
            return ["physical_status"]
    if domain == "career":
        if "job title" in lowered or "director" in lowered:
            return ["job_title"]
        if "employer" in lowered or "works at" in lowered:
            return ["employer"]
    if domain == "preference":
        if "tea" in lowered or "drink" in lowered:
            return ["beverage"]
        if "cat" in lowered or "dog" in lowered or "pet" in lowered:
            return ["pet"]
        if "read" in lowered or "book" in lowered:
            return ["reading"]
    if domain == "relationship":
        if "father" in lowered:
            return ["father"]
        if "mother" in lowered:
            return ["mother"]
        if "friend" in lowered:
            return ["friend"]
    return [fallback_slot_for_kind(kind)]


def fallback_slot_for_kind(kind: str) -> str:
    return {
        "current_state": "state",
        "profile": "attribute",
        "event": "event",
        "transition": "change",
        "attempt": "attempt",
        "plan": "plan",
        "relationship": "relation",
        "preference": "preference",
        "habit": "habit",
        "rule": "rule",
    }.get(kind, "fact")


def suffix_after_subject(value: str, subject_key: str) -> str:
    normalized = normalize_path(value)
    subject_variants = {
        subject_key,
        subject_key.replace("_", "."),
        subject_key.replace("_", " "),
    }
    for variant in sorted(subject_variants, key=len, reverse=True):
        if normalized == variant:
            return ""
        if normalized.startswith(variant + "."):
            return normalized[len(variant) + 1 :]
        if normalized.startswith(variant + "_"):
            return normalized[len(variant) + 1 :]
    return normalized


def normalize_bucket_type(value: str) -> str:
    value = value.strip().lower()
    mapping = {
        "persona": "profile",
        "person": "profile",
        "event": "timeline",
        "plan": "timeline",
    }
    if value in {"timeline", "list", "relationship", "preference", "profile", "evidence"}:
        return value
    return mapping.get(value, "evidence")


def normalize_kind(value: str, bucket_type: str, text: str) -> str:
    raw = value.strip()
    lowered = raw.lower()
    mapping = {
        "k": "",
        "persona memory": "profile",
        "event memory": "event",
        "goal": "plan",
        "current": "current_state",
    }
    lowered = mapping.get(lowered, lowered)
    allowed = {
        "profile",
        "current_state",
        "transition",
        "event",
        "plan",
        "attempt",
        "list",
        "relationship",
        "preference",
        "habit",
        "evidence",
        "observation",
        "rule",
    }
    if lowered in allowed:
        return lowered
    if bucket_type == "profile":
        return "profile"
    if bucket_type == "relationship":
        return "relationship"
    if bucket_type == "preference":
        return "preference"
    if bucket_type == "list":
        return "list"
    if re.search(r"\b(plan|plans|will|intend|considering)\b", text, re.IGNORECASE):
        return "plan"
    if re.search(r"\bchanged? from\b|\btransition", text, re.IGNORECASE):
        return "transition"
    if bucket_type == "timeline":
        return "event"
    return "evidence"


def normalize_status(value: str, kind: str, text: str) -> str:
    lowered = value.strip().lower()
    mapping = {
        "m": "",
        "pending": "planned",
        "current": "observed",
        "resolved": "observed",
        "updated": "observed",
        "update": "observed",
        "true": "observed",
        "interference": "reported",
    }
    lowered = mapping.get(lowered, lowered)
    if lowered in {"observed", "asserted", "reported", "planned", "hypothetical"}:
        return lowered
    if kind == "plan" or re.search(r"\b(plan|plans|will|intend|considering)\b", text, re.IGNORECASE):
        return "planned"
    return "observed"


def enforce_two_layer_predicate(value: str) -> str:
    parts = [part for part in value.split(".") if part]
    if not parts:
        return "evidence.fact"
    if len(parts) == 1:
        return f"evidence.{parts[0]}"
    return f"{parts[0]}.{'_'.join(parts[1:])}"


def normalize_path(value: str) -> str:
    value = value.strip()
    value = value.replace("::", ".")
    value = value.replace("/", ".")
    value = value.replace(":", ".")
    value = re.sub(r"(?i)'s\b", "", value)
    value = re.sub(r"[\[\]{}()\"'，,;；]+", " ", value)
    value = re.sub(r"\s+", "_", value.strip())
    value = re.sub(r"_+", "_", value)
    value = re.sub(r"\.+", ".", value)
    return value.strip("._-").lower()


def normalize_key_atom(value: str) -> str:
    value = normalize_path(value)
    value = value.replace(".", "_")
    value = re.sub(r"[^0-9a-zA-Z_\-\u4e00-\u9fff]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_-").lower()


def split_key_tokens(value: str) -> list[str]:
    normalized = normalize_path(value).replace(".", "_")
    return [token for token in normalized.split("_") if token]


def is_date_token(token: str) -> bool:
    return bool(DATE_TOKEN_RE.match(token))


def stable_clean_fact_id(record: dict[str, Any], writer: str, index: int, subject: str, predicate: str, text: str) -> str:
    import hashlib

    payload = "|".join(
        [
            str(record.get("record_id", "")),
            writer,
            str(index),
            subject,
            predicate,
            " ".join(text.split())[:200],
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def new_writer_stats() -> dict[str, Any]:
    return {
        "facts": 0,
        "unique_bucket_keys": Counter(),
        "unique_fact_keys": Counter(),
        "unique_subject_keys": Counter(),
        "unique_predicate_keys": Counter(),
        "flags": Counter(),
        "predicate_domains": Counter(),
    }


def update_writer_stats(stats: dict[str, Any], fact: dict[str, Any], clean: dict[str, Any]) -> None:
    stats["facts"] += 1
    stats["unique_bucket_keys"][str(fact.get("bucket_key", ""))] += 1
    stats["unique_fact_keys"][str(fact.get("fact_key", ""))] += 1
    stats["unique_subject_keys"][clean["subject_key"]] += 1
    stats["unique_predicate_keys"][clean["predicate_key"]] += 1
    stats["predicate_domains"][clean["predicate_key"].split(".", 1)[0]] += 1
    stats["flags"].update(clean.get("postprocess_flags", []))


def finalize_summary(summary: dict[str, Any]) -> None:
    for stats in summary["writers"].values():
        stats["unique_bucket_key_count"] = len(stats.pop("unique_bucket_keys"))
        stats["unique_fact_key_count"] = len(stats.pop("unique_fact_keys"))
        subject_counter = stats.pop("unique_subject_keys")
        predicate_counter = stats.pop("unique_predicate_keys")
        stats["unique_subject_key_count"] = len(subject_counter)
        stats["unique_predicate_key_count"] = len(predicate_counter)
        stats["top_subject_keys"] = subject_counter.most_common(20)
        stats["top_predicate_keys"] = predicate_counter.most_common(30)
        stats["flags"] = dict(stats["flags"].most_common())
        stats["predicate_domains"] = dict(stats["predicate_domains"].most_common())


def should_sample(clean: dict[str, Any]) -> bool:
    flags = set(clean.get("postprocess_flags", []))
    return bool(flags) or clean["predicate_key"].split(".", 1)[0] in {"health", "career", "possession"}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
