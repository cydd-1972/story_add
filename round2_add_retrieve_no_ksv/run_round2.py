#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from local_vllm_writer import LocalVLLMWriter, parse_facts
from memory_system.models import MemoryChild, MemoryData, MemoryRecord, SourceMessage
from memory_system.semantic import OpenAICompatibleEmbeddingClient, SemanticMemoryRetriever
from memory_system.source_adapters import AdaptedConversation, AdaptedMessage, AdaptedUnit
from memory_system.store import MemoryStore
from memory_system.time_utils import anchor_time_from_unit, resolved_time_from_text
BUCKET_TYPES = ("profile", "timeline", "preference", "relationship", "evidence", "list")
INTERACTIVE_NOVEL_CONTEXT = "Interactive-fiction transcript. speakerA is player-side input; speakerB is the narrative engine, not a character. Second-person narration refers to the player-controlled protagonist unless the story establishes a named identity. Separate attempted choices from outcomes narrated by speakerB."
LOCOMO_CONTEXT = "Long-running conversation between two named people. Store durable personal facts, events, relationships, preferences, plans, and explicit changes supported by the text."
HALUMEM_CONTEXT = "Long-running user-assistant conversation. Store facts about the user and explicitly named people or events; assistant acknowledgements are not independent evidence."
def load_env(path: Path) -> None:
    if not path.exists(): return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1); os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
def load_conversation(path: Path) -> AdaptedConversation:
    data = json.loads(path.read_text(encoding="utf-8")); units = []
    for raw in data.get("units") or data.get("sessions") or []:
        messages = [AdaptedMessage(str(m["source_id"]), str(m.get("speaker", "")), str(m.get("text", "")), dict(m.get("metadata") or {})) for m in raw.get("messages", [])]
        units.append(AdaptedUnit(str(raw["unit_id"]), str(raw.get("unit_type", "session")), messages, dict(raw.get("metadata") or {})))
    semantics = data.get("speaker_semantics") or {}
    speaker_a = data.get("speaker_a") or ("speakerA" if "speakerA" in semantics else "user")
    speaker_b = data.get("speaker_b") or ("speakerB" if "speakerB" in semantics else "assistant")
    conversation_id = data.get("conversation_id") or data.get("trajectory_id")
    if not conversation_id: raise ValueError(f"missing conversation_id/trajectory_id: {path}")
    return AdaptedConversation(str(conversation_id), str(data["dataset_name"]), str(speaker_a), str(speaker_b), units, [], data)
def source_messages(unit: AdaptedUnit) -> list[SourceMessage]:
    digits = "".join(c for c in unit.unit_id if c.isdigit()); turn = int(digits) if digits else 0
    return [SourceMessage(id=m.source_id, turn=turn, role=m.speaker, text=m.text, session_id=unit.unit_id) for m in unit.messages]  # type: ignore[arg-type]
def is_interactive_novel(conversation: AdaptedConversation) -> bool:
    metadata = conversation.metadata or {}
    return metadata.get("prompt_variant") == "round2_story" or metadata.get("dataset") == "story" or conversation.dataset_name in {"story", "story_qa", "interactive_novel_sft"}
def dataset_context_for(conversation: AdaptedConversation) -> str:
    if is_interactive_novel(conversation): return INTERACTIVE_NOVEL_CONTEXT
    metadata = conversation.metadata or {}
    if metadata.get("dataset") == "locomo" or conversation.dataset_name.startswith("locomo"): return LOCOMO_CONTEXT
    return HALUMEM_CONTEXT
def speaker_semantics_for(conversation: AdaptedConversation) -> dict[str, str]:
    if is_interactive_novel(conversation):
        return {conversation.speaker_a: "player-side input", conversation.speaker_b: "narrative engine"}
    return {"speaker_a": conversation.speaker_a, "speaker_b": conversation.speaker_b}
def retrieve(store: MemoryStore, embedder: Any, unit: AdaptedUnit, threshold: float, top_k: int) -> dict[str, list[dict[str, Any]]]:
    found = SemanticMemoryRetriever(store, embedder, threshold=threshold, top_k=top_k, bucket_types=BUCKET_TYPES).retrieve_existing(unit.query_text)
    return {b: [{"score": c.score, "memory": c.memory.to_dict()} for c in found.get(b, [])] for b in BUCKET_TYPES}
def predicate_from_text(text: str) -> str:
    match = re.search(r"\[fact_key=([^\]]+)\]", text); return match.group(1) if match else "memory.fact"
def strip_tags(text: str) -> str:
    return re.sub(r"^\[fact_key=[^\]]+\]\s*\[kind=[^\]]+\]\s*\[status=[^\]]+\]\s*\[validity=[^\]]+\]\s*::\s*", "", text).strip()
def clean_retrieved(raw: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    output = {b: [] for b in BUCKET_TYPES}
    for bucket, entries in raw.items():
        for entry in entries:
            data = (entry.get("memory") or {}).get("data", {})
            facts = [{"predicate_key": str(c.get("predicate_key") or predicate_from_text(str(c.get("text", "")))), "text": strip_tags(str(c.get("text", ""))), "source_ids": list(c.get("source_ids") or [])} for c in data.get("content", []) if str(c.get("text", "")).strip()]
            if facts: output.setdefault(bucket, []).append({"score": entry.get("score"), "memory": {"bucket_type": bucket, "subject_key": str(data.get("bucket_key", "")), "facts": facts}})
    return output
def flat_facts_to_operations(payload: dict[str, Any], retrieved: dict[str, list[dict[str, Any]]], unit: AdaptedUnit) -> list[MemoryRecord]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for fact in payload.get("facts", []):
        if not isinstance(fact, dict): continue
        bucket, subject, predicate, text = [str(fact.get(k, "")).strip() for k in ("bucket_type", "subject_key", "predicate_key", "text")]; source_ids = [str(v) for v in (fact.get("source_ids") or [])]
        if bucket in BUCKET_TYPES and subject and re.fullmatch(r"[^.]+\.[^.]+", predicate) and text and source_ids: groups.setdefault((bucket, subject), []).append({"predicate_key": predicate, "text": text, "source_ids": source_ids})
    records = []
    for (bucket, subject), facts in groups.items():
        parent = next((x.get("memory", {}) for x in retrieved.get(bucket, []) if str((x.get("memory") or {}).get("data", {}).get("bucket_key", "")).casefold() == subject.casefold()), None); data = (parent or {}).get("data", {})
        existing = {str(c.get("predicate_key") or predicate_from_text(str(c.get("text", "")))): c for c in data.get("content", [])}; anchor = anchor_time_from_unit(unit)
        children = [MemoryChild(id=str(existing.get(f["predicate_key"], {}).get("id", "null")), text=f["text"], source_ids=f["source_ids"], predicate_key=f["predicate_key"], anchor_time=anchor, resolved_time=resolved_time_from_text(f["text"], anchor)) for f in facts]
        records.append(MemoryRecord(id=str((parent or {}).get("id", "null")), data=MemoryData(bucket, subject, "UPDATE" if parent else "ADD", children)))
    return records
def run(input_path: Path, output_path: Path, model_path: Path, model_id: str, prompt_path: Path, embedding_model: str, threshold: float, top_k: int, history_window: int, max_units: int | None, tensor_parallel_size: int, gpu_memory_utilization: float, max_model_len: int | None, max_tokens: int, dtype: str, enforce_eager: bool) -> None:
    conversation = load_conversation(input_path); client = LocalVLLMWriter(model_path, tensor_parallel_size=tensor_parallel_size, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, max_tokens=max_tokens, dtype=dtype, enforce_eager=enforce_eager); embedder = OpenAICompatibleEmbeddingClient(os.environ["EMBEDDING_API_KEY"], os.environ["EMBEDDING_API_BASE"], embedding_model, dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "0")), max_input_chars=4000, batch_size=4, timeout_s=180, max_retries=10); prompt = prompt_path.read_text(encoding="utf-8"); store, history, rows = MemoryStore(), [], []
    for unit in conversation.units[:max_units] if max_units else conversation.units:
        store.add_sources(source_messages(unit)); raw = retrieve(store, embedder, unit, threshold, top_k); user = {"dataset_context": dataset_context_for(conversation), "speaker_semantics": speaker_semantics_for(conversation), "history_turns": [x.to_dict() for x in history[-history_window:]], "current_turn": unit.to_dict(), "retrieved_memory_by_bucket": clean_retrieved(raw)}; raw_response = client.complete(prompt, json.dumps(user, ensure_ascii=False)); payload = parse_facts(raw_response); errors = []
        for operation in flat_facts_to_operations(payload, raw, unit):
            try: store.apply_operation(operation)
            except Exception as exc: errors.append(str(exc))
        rows.append({"unit_id": unit.unit_id, "writer_input": user, "retrieved_memory_content": clean_retrieved(raw), "writer_facts": payload.get("facts", []), "writer_raw_response": raw_response, "errors": errors}); history.append(unit)
    processed_count = len(rows); complete = processed_count == len(conversation.units); status = "completed" if complete else "partial"
    output_path.mkdir(parents=True, exist_ok=True); (output_path / "final_store.json").write_text(json.dumps(store.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"); (output_path / "retrieved_memory_content.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"format_version": "round2_no_ksv_add_v1", "job_id": str(conversation.metadata.get("job_id") or conversation.conversation_id), "dataset": str(conversation.metadata.get("dataset") or conversation.dataset_name), "conversation_id": conversation.conversation_id, "input_file": str(input_path), "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(), "prompt_file": str(prompt_path), "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(), "model": model_id, "model_path": str(model_path), "settings": {"temperature": 0.0, "enable_thinking": False, "max_tokens": max_tokens, "max_model_len": max_model_len, "history_window_units": history_window, "retrieval": "dense_cosine_parent", "embedding_model": embedding_model, "embedding_dimensions": int(os.getenv("EMBEDDING_DIMENSIONS", "0")), "retrieval_threshold": threshold, "retrieval_top_k_per_bucket": top_k, "bucket_types": list(BUCKET_TYPES), "target_fields": ["bucket_type", "subject_key", "predicate_key", "text", "source_ids"], "excluded_target_fields": ["kind", "status", "validity"]}, "processed_unit_count": processed_count, "unit_count": len(conversation.units), "status": status}
    (output_path / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); (output_path / "checkpoint.json").write_text(json.dumps({"format_version": "round2_no_ksv_checkpoint_v1", "status": status, "model": model_id, "next_unit_index": processed_count, "unit_count": len(conversation.units)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
def main() -> None:
    parser = argparse.ArgumentParser(description="Round2 no-KSV local-vLLM writer through cleaned retrieval content"); parser.add_argument("--input", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--model-path", type=Path, required=True); parser.add_argument("--model-id", help="Stable checkpoint identifier recorded in manifests and reused as --add-model during QA; defaults to --model-path."); parser.add_argument("--prompt-file", type=Path, default=ROOT / "prompts/no_ksv/prompt.txt", help="Exact no-KSV system prompt; defaults to the copy bundled with this runner."); parser.add_argument("--env", type=Path, default=ROOT / ".env"); parser.add_argument("--embedding-model", default=None); parser.add_argument("--threshold", type=float, default=0.6); parser.add_argument("--top-k", type=int, default=5); parser.add_argument("--history-window", type=int, default=2); parser.add_argument("--max-units", type=int); parser.add_argument("--tensor-parallel-size", type=int, default=1); parser.add_argument("--gpu-memory-utilization", type=float, default=0.90); parser.add_argument("--max-model-len", type=int, default=65536); parser.add_argument("--max-tokens", type=int, default=4096); parser.add_argument("--dtype", default="auto"); parser.add_argument("--enforce-eager", action="store_true"); args = parser.parse_args(); load_env(args.env); run(args.input, args.output, args.model_path, args.model_id or str(args.model_path), args.prompt_file, args.embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-v4"), args.threshold, args.top_k, args.history_window, args.max_units, args.tensor_parallel_size, args.gpu_memory_utilization, args.max_model_len, args.max_tokens, args.dtype, args.enforce_eager)
if __name__ == "__main__": main()
