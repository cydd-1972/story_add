from __future__ import annotations

import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .env_config import V6Config
from .llm_client import OpenAICompatibleChatClient, parse_json_object
from .metrics import sentence_bleu, token_f1
from .models import BucketType, MemoryRecord, SourceMessage
from .prompts import PromptBuilder
from .semantic import OpenAICompatibleEmbeddingClient, SemanticMemoryRetriever, embedding_search_items
from .source_adapters import AdaptedConversation, AdaptedUnit, adapter_for_path
from .sparse import sparse_search_items
from .store import MemoryStore
from .time_utils import anchor_time_from_unit, resolved_time_from_text
from .v6_prompts import ANSWER_PROMPT, ANSWER_PROMPT_NL, EVAL_PROMPT, SEARCH_PROMPT
from .writers import BucketWriter, CoordinatedBucketWriter, ModelClient

DEFAULT_BUCKET_TYPES: tuple[BucketType, ...] = ("person", "location", "event", "item")


def bucket_types_from_env() -> tuple[BucketType, ...]:
    raw = os.getenv("V6_BUCKET_TYPES", "")
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(values) if values else DEFAULT_BUCKET_TYPES


DEFAULT_DATASETS: tuple[str, ...] = ("locomo_refined.json", "HaluMem-Medium.jsonl")
_MCQ_OPTION_RE = re.compile(r"^[A-Fa-f][\.．、\)]\s*")
_MCQ_HINT_RE = re.compile(r"(唯一正确选项|\(X\)|（X）)")

QA_RESULTS_FILE = "qa_results.jsonl"
EVIDENCE_CATALOG_FILE = "evidence_catalog.jsonl"
ADD_SNAPSHOT_FILE = "add_snapshot.jsonl"
EVALUATION_METRICS_FILE = "evaluation_metrics.json"
LLM_TRACE_FILE = "llm_trace.jsonl"

_LEGACY_ALIASES = {
    "add_snapshot.json": ADD_SNAPSHOT_FILE,
    "search_results.json": QA_RESULTS_FILE,
    "search_results_answerhistory.json": QA_RESULTS_FILE,
    "evaluation_metrics_answerhistory.json": EVALUATION_METRICS_FILE,
}


@dataclass
class BenchmarkResult:
    add_snapshot: list[dict[str, Any]] = field(default_factory=list)
    search_results: list[dict[str, Any]] = field(default_factory=list)
    evaluation_metrics: list[dict[str, Any]] = field(default_factory=list)
    llm_trace: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, Any] = field(default_factory=dict)


class ChatModelClient(ModelClient):
    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        trace: list[dict[str, Any]],
        stage: str,
        max_tokens: int = 2048,
    ) -> None:
        self.client = client
        self.trace = trace
        self.stage = stage
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str | None:
        started = time.perf_counter()
        try:
            response = self.client.complete(prompt, max_tokens=self.max_tokens)
            self.trace.append(
                {
                    "stage": self.stage,
                    "model": self.client.model,
                    "prompt": prompt,
                    "output": response.text,
                    "elapsed_ms": response.elapsed_ms,
                    "error": None,
                }
            )
            return response.text
        except Exception as exc:
            self.trace.append(
                {
                    "stage": self.stage,
                    "model": self.client.model,
                    "prompt": prompt,
                    "output": "",
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "error": str(exc),
                }
            )
            return None


class BucketBenchmarkRunner:
    def __init__(
        self,
        config: V6Config,
        prompt_dir: str | Path = "prompts",
        output_dir: str | Path = "outputs/benchmark",
        threshold: float = 0.6,
        writer_top_k: int = 5,
        search_mode: str = "vector",
    ) -> None:
        self.config = config
        self.prompt_dir = Path(prompt_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.writer_top_k = writer_top_k
        if search_mode not in {"vector", "llm"}:
            raise ValueError("search_mode must be 'vector' or 'llm'")
        self.search_mode = search_mode
        self.bucket_types = bucket_types_from_env()

    def run_path(
        self,
        dataset_path: str | Path,
        add_model: str,
        max_conversations: int = 3,
        max_units: int | None = None,
        max_questions: int | None = None,
        force_restart: bool = False,
    ) -> BenchmarkResult:
        conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=max_conversations)
        run_dir = self._run_dir(add_model, conversations[0].dataset_name if conversations else Path(dataset_path).stem)
        if force_restart:
            reset_run_artifacts(run_dir)
        elif is_completed_run(run_dir):
            # A completed run is immutable. Returning its persisted records makes
            # command retries safe and avoids silently appending a second copy.
            return _load_persisted_result(run_dir)

        result = BenchmarkResult(
            timings={
                "started_at": time.time(),
                "dataset_path": str(dataset_path),
                "add_model": add_model,
                "max_conversations": max_conversations,
                "max_units": max_units,
                "max_questions": max_questions,
                "search_mode": self.search_mode,
                "bucket_types": list(self.bucket_types),
            }
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        previous_result = _load_persisted_result(run_dir)
        if previous_result.add_snapshot or previous_result.search_results or previous_result.llm_trace:
            result = previous_result
            result.timings.update(
                {
                    "resumed_at": time.time(),
                    "dataset_path": str(dataset_path),
                    "add_model": add_model,
                    "max_conversations": max_conversations,
                    "max_units": max_units,
                    "max_questions": max_questions,
                    "search_mode": self.search_mode,
                    "bucket_types": list(self.bucket_types),
                }
            )
            # Unit-level Add progress cannot reconstruct a MemoryStore safely. Drop
            # only an unfinished conversation and restart that conversation cleanly.
            _discard_unfinished_add_progress(result, run_dir)
        add_client = OpenAICompatibleChatClient(
            self.config.add_api_key,
            self.config.add_api_base,
            add_model,
            timeout_s=int(os.getenv("V6_ADD_TIMEOUT_S", "120")),
            max_retries=10,
        )
        search_client = OpenAICompatibleChatClient(
            self.config.search_answer_api_key,
            self.config.search_answer_api_base,
            self.config.search_model,
            max_retries=10,
        )
        answer_client = OpenAICompatibleChatClient(
            self.config.search_answer_api_key,
            self.config.search_answer_api_base,
            self.config.answer_model,
            max_retries=10,
        )
        eval_client = OpenAICompatibleChatClient(
            self.config.evaluator_api_key,
            self.config.evaluator_api_base,
            self.config.evaluator_model,
            max_retries=10,
        )
        embedding_client = OpenAICompatibleEmbeddingClient(
            self.config.embedding_api_key,
            self.config.embedding_api_base,
            self.config.embedding_model,
            dimensions=self.config.embedding_dimensions,
            max_input_chars=1200,
            batch_size=4,
            max_retries=10,
        )
        self._flush_outputs(run_dir, result)
        for conversation_index, conversation in enumerate(conversations):
            store = _stored_final_store(result.add_snapshot, conversation.conversation_id)
            if store is None:
                result.timings["stage"] = "add"
                self._flush_outputs(run_dir, result)
                store = MemoryStore()
                self._run_add(conversation, store, add_client, embedding_client, result, run_dir, max_units=max_units)
                # Persist the completed store before downstream QA. A crash during
                # QA can then resume without paying for Add again.
                result.add_snapshot.append(
                    {
                        "dataset": conversation.dataset_name,
                        "conversation_id": conversation.conversation_id,
                        "conversation_index": conversation_index,
                        "add_model": add_model,
                        "type": "final_store",
                        "store": store.to_dict(),
                    }
                )
                result.timings["stage"] = "qa"
                self._flush_outputs(run_dir, result)
            if _conversation_qa_completed(result.evaluation_metrics, conversation, max_questions):
                continue
            result.timings["stage"] = "qa"
            self._flush_outputs(run_dir, result)
            self._run_qa(conversation, store, search_client, answer_client, eval_client, embedding_client, result, run_dir, max_questions=max_questions)
            result.timings["last_completed_conversation"] = {
                "dataset": conversation.dataset_name,
                "conversation_id": conversation.conversation_id,
                "conversation_index": conversation_index,
                "completed_at": time.time(),
            }
            self._flush_outputs(run_dir, result)
        result.timings["finished_at"] = time.time()
        result.timings["stage"] = "completed"
        result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
        self._flush_outputs(run_dir, result)
        return result

    def _run_add(
        self,
        conversation: AdaptedConversation,
        store: MemoryStore,
        add_client: OpenAICompatibleChatClient,
        embedding_client: OpenAICompatibleEmbeddingClient,
        result: BenchmarkResult,
        run_dir: Path,
        max_units: int | None,
    ) -> None:
        prompt_builder = PromptBuilder(self.prompt_dir)
        model_client = ChatModelClient(add_client, result.llm_trace, stage="add", max_tokens=4096)
        writer = BucketWriter(prompt_builder, model_client)
        coordinated_writer = CoordinatedBucketWriter(prompt_builder, model_client)
        use_coordinated_writer = os.getenv("V6_COORDINATED_ADD") == "1"
        units = conversation.units[:max_units] if max_units else conversation.units
        skip_bucket_write = self.config.search_source_unit == "raw_session"
        history: list[AdaptedUnit] = []
        for unit in units:
            unit_started = time.perf_counter()
            store.add_sources(_source_messages(unit))
            if skip_bucket_write:
                result.add_snapshot.append(
                    {
                        "dataset": conversation.dataset_name,
                        "conversation_id": conversation.conversation_id,
                        "unit_id": unit.unit_id,
                        "unit_type": unit.unit_type,
                        "retrieved_memory_counts": {bucket: 0 for bucket in self.bucket_types},
                        "applied_operations": 0,
                        "errors": [],
                        "memory_parent_count": len(store.memories),
                        "memory_child_count": sum(len(memory.data.content) for memory in store.memories),
                        "skip_bucket_write": True,
                        "timings_ms": {"add_unit_ms": (time.perf_counter() - unit_started) * 1000},
                    }
                )
                self._flush_outputs(run_dir, result)
                history.append(unit)
                continue
            semantic_retriever = SemanticMemoryRetriever(
                store,
                embedding_client,
                threshold=self.threshold,
                top_k=self.writer_top_k,
                bucket_types=self.bucket_types,
            )
            semantic_candidates = semantic_retriever.retrieve_existing(unit.query_text)
            applied = 0
            errors = []

            if use_coordinated_writer:
                retrieved_by_bucket = {
                    bucket: [
                        {"score": item.score, "memory": item.memory.to_dict()}
                        for item in semantic_candidates.get(bucket, [])
                    ]
                    for bucket in self.bucket_types
                }
                try:
                    coordinated_operations, coordinated_errors = coordinated_writer.write_buckets(
                        bucket_types=self.bucket_types,
                        retrieved_memory=retrieved_by_bucket,
                        history_turns=history[-self.config.add_history_window :],
                        current_turn=unit,
                        speaker_a=conversation.speaker_a,
                        speaker_b=conversation.speaker_b,
                    )
                    errors.extend({"coordinated": True, "error": error} for error in coordinated_errors)
                except Exception as exc:
                    coordinated_operations = []
                    errors.append({"coordinated": True, "error": str(exc)})

                for operation in coordinated_operations:
                    _attach_time_fields(operation, unit)
                    try:
                        if store.apply_operation(operation) is not None:
                            applied += 1
                    except Exception as exc:
                        errors.append(
                            {
                                "coordinated": True,
                                "bucket_type": getattr(operation.data, "bucket_type", ""),
                                "bucket_key": getattr(operation.data, "bucket_key", ""),
                                "error": str(exc),
                            }
                        )
                result.add_snapshot.append(
                    {
                        "dataset": conversation.dataset_name,
                        "conversation_id": conversation.conversation_id,
                        "unit_id": unit.unit_id,
                        "unit_type": unit.unit_type,
                        "retrieved_memory_counts": {
                            bucket: len(semantic_candidates.get(bucket, []))
                            for bucket in self.bucket_types
                        },
                        "applied_operations": applied,
                        "errors": errors,
                        "memory_parent_count": len(store.memories),
                        "memory_child_count": sum(len(memory.data.content) for memory in store.memories),
                        "timings_ms": {"add_unit_ms": (time.perf_counter() - unit_started) * 1000},
                    }
                )
                self._flush_outputs(run_dir, result)
                history.append(unit)
                continue

            def write_one_bucket(bucket_type: BucketType) -> tuple[BucketType, MemoryRecord | None, Exception | None]:
                retrieved = [
                    {"score": item.score, "memory": item.memory.to_dict()}
                    for item in semantic_candidates.get(bucket_type, [])
                ]
                try:
                    operation = writer.write_bucket(
                        bucket_type=bucket_type,
                        retrieved_memory=retrieved,
                        history_turns=history[-self.config.add_history_window :],
                        current_turn=unit,
                        speaker_a=conversation.speaker_a,
                        speaker_b=conversation.speaker_b,
                    )
                except Exception as exc:
                    return bucket_type, None, exc
                return bucket_type, operation, None

            # All bucket prompts inspect the same pre-unit store. Generate them in
            # parallel, then apply their operations in stable bucket order so the
            # resulting store and checkpoint remain deterministic.
            bucket_concurrency = max(1, int(os.getenv("V6_ADD_BUCKET_CONCURRENCY", "1")))
            operations: dict[BucketType, tuple[MemoryRecord | None, Exception | None]] = {}
            if bucket_concurrency == 1 or len(self.bucket_types) == 1:
                for bucket_type in self.bucket_types:
                    _, operation, error = write_one_bucket(bucket_type)
                    operations[bucket_type] = (operation, error)
            else:
                with ThreadPoolExecutor(max_workers=min(bucket_concurrency, len(self.bucket_types))) as executor:
                    futures = [executor.submit(write_one_bucket, bucket_type) for bucket_type in self.bucket_types]
                    for future in as_completed(futures):
                        bucket_type, operation, error = future.result()
                        operations[bucket_type] = (operation, error)

            for bucket_type in self.bucket_types:
                operation, error = operations[bucket_type]
                if error is not None:
                    errors.append({"bucket_type": bucket_type, "error": str(error)})
                    continue
                if operation is None:
                    continue
                _attach_time_fields(operation, unit)
                try:
                    if store.apply_operation(operation) is not None:
                        applied += 1
                except Exception as exc:
                    errors.append(
                        {
                            "bucket_type": bucket_type,
                            "bucket_key": getattr(operation.data, "bucket_key", ""),
                            "error": str(exc),
                        }
                    )
            result.add_snapshot.append(
                {
                    "dataset": conversation.dataset_name,
                    "conversation_id": conversation.conversation_id,
                    "unit_id": unit.unit_id,
                    "unit_type": unit.unit_type,
                    "retrieved_memory_counts": {
                        bucket: len(semantic_candidates.get(bucket, []))
                        for bucket in self.bucket_types
                    },
                    "applied_operations": applied,
                    "errors": errors,
                    "memory_parent_count": len(store.memories),
                    "memory_child_count": sum(len(memory.data.content) for memory in store.memories),
                    "timings_ms": {"add_unit_ms": (time.perf_counter() - unit_started) * 1000},
                }
            )
            self._flush_outputs(run_dir, result)
            history.append(unit)

    def _run_qa(
        self,
        conversation: AdaptedConversation,
        store: MemoryStore,
        search_client: OpenAICompatibleChatClient,
        answer_client: OpenAICompatibleChatClient,
        eval_client: OpenAICompatibleChatClient,
        embedding_client: OpenAICompatibleEmbeddingClient,
        result: BenchmarkResult,
        run_dir: Path,
        max_questions: int | None,
    ) -> None:
        flat_memory = flatten_store_for_downstream(store)
        vector_cache: dict[str, list[float]] = {}
        questions = conversation.questions[:max_questions] if max_questions else conversation.questions
        use_sparse = self.config.retrieval == "sparse"
        if self.search_mode == "vector" and flat_memory and not use_sparse:
            embedding_search_items("__warmup__", flat_memory, embedding_client, top_k=0, cache=vector_cache)

        question_items = list(enumerate(questions))
        rows: list[dict[str, Any] | None] = [None] * len(question_items)
        search_offset = len(result.search_results)

        def rank_items(query: str, items: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
            if use_sparse:
                return sparse_search_items(query, items, top_k=top_k)
            return embedding_search_items(query, items, embedding_client, top_k=top_k, cache=vector_cache)

        def search_one(index: int, question: Any) -> dict[str, Any]:
            search_started = time.perf_counter()
            query_text = (
                strip_mcq_options(question.question)
                if self.config.answer_strip_mcq
                else question.question
            )
            if self.search_mode == "vector":
                selected_memories: list[dict[str, Any]] = []
                selected_sources: list[dict[str, Any]] = []
                if self.config.search_source_unit == "raw_session":
                    source_candidates = _all_session_candidates(
                        store,
                        session_dates=_session_date_map(conversation),
                    )
                    selected_sources = rank_items(
                        query_text,
                        source_candidates,
                        self.config.search_source_top_k or self.config.search_top_k,
                    )
                    selected = [dict(item, kind=item.get("kind", "session")) for item in selected_sources]
                else:
                    selected_memories = rank_items(query_text, flat_memory, self.config.search_top_k)
                    if self.config.search_source_top_k > 0:
                        if self.config.search_source_unit == "session":
                            source_candidates = _session_candidates_from_memories(
                                selected_memories,
                                store,
                                session_dates=_session_date_map(conversation),
                            )
                        else:
                            source_candidates = _source_candidates_from_memories(selected_memories, store)
                        selected_sources = rank_items(query_text, source_candidates, self.config.search_source_top_k)
                    if self.config.answer_include_memory:
                        selected = _combine_memory_and_source_items(selected_memories, selected_sources)
                    else:
                        selected = [dict(item, kind=item.get("kind", "source")) for item in selected_sources]
                selected_ids = [str(item["id"]) for item in selected]
                _trace(
                    result,
                    "search_sparse" if use_sparse else "search_vector",
                    "bm25" if use_sparse else embedding_client.model,
                    query_text,
                    json.dumps(
                        {
                            "ids": selected_ids,
                            "retrieval": self.config.retrieval,
                            "memory_top_k": self.config.search_top_k,
                            "source_top_k": self.config.search_source_top_k,
                            "source_unit": self.config.search_source_unit,
                            "answer_include_memory": self.config.answer_include_memory,
                            "answer_strip_mcq": self.config.answer_strip_mcq,
                            "selected_memory_ids": [item["id"] for item in selected_memories]
                            if self.config.answer_include_memory
                            else [],
                            "selected_source_ids": [
                                item.get("session_id") or item.get("source_id") for item in selected_sources
                            ],
                            "global_top_k": self.config.search_top_k,
                        },
                        ensure_ascii=False,
                    ),
                    (time.perf_counter() - search_started) * 1000,
                    None,
                )
            else:
                search_prompt = SEARCH_PROMPT.format(
                    question=query_text,
                    memory_list=json.dumps(
                        [{"id": item["id"], "text": item["text"], "type": item["bucket_type"]} for item in flat_memory],
                        ensure_ascii=False,
                        indent=2,
                    ),
                    top_k=self.config.search_top_k,
                )
                selected_ids = []
                try:
                    search_response = search_client.complete(search_prompt, max_tokens=2048)
                    selected_ids = [str(value) for value in parse_json_object(search_response.text).get("ids", [])]
                    _trace(result, "search", search_client.model, search_prompt, search_response.text, search_response.elapsed_ms, None)
                except Exception as exc:
                    _trace(result, "search", search_client.model, search_prompt, "", 0.0, str(exc))
                selected = [item for item in flat_memory if item["id"] in set(selected_ids)]
            return {
                "index": index,
                "question_id": f"{conversation.conversation_id}:{index}",
                "dataset": conversation.dataset_name,
                "conversation_id": conversation.conversation_id,
                "question": query_text if self.config.answer_strip_mcq else question.question,
                "question_raw": question.question,
                "gold_answer": question.gold_answers,
                "evidence": question.evidence,
                "selected_memory_ids": selected_ids,
                "selected_memories": selected,
                "search_ms": (time.perf_counter() - search_started) * 1000,
            }

        with ThreadPoolExecutor(max_workers=max(1, self.config.search_concurrency)) as executor:
            futures = [executor.submit(search_one, index, question) for index, question in question_items]
            for future in as_completed(futures):
                row = future.result()
                rows[row["index"]] = row
        for row in rows:
            assert row is not None
            result.search_results.append(dict(row))
        self._flush_outputs(run_dir, result)

        def answer_one(index: int, row: dict[str, Any]) -> dict[str, Any]:
            answer_started = time.perf_counter()
            prompt_template = ANSWER_PROMPT_NL if self.config.answer_strip_mcq else ANSWER_PROMPT
            answer_prompt = prompt_template.format(
                memory_history=_format_answer_history(row["selected_memories"]),
                question=row["question"],
            )
            predicted = "Unknown"
            try:
                answer_response = answer_client.complete(answer_prompt, max_tokens=1024)
                predicted = answer_response.text.strip() or "Unknown"
                _trace(result, "answer", answer_client.model, answer_prompt, predicted, answer_response.elapsed_ms, None)
            except Exception as exc:
                _trace(result, "answer", answer_client.model, answer_prompt, "", 0.0, str(exc))
            row = dict(row)
            row.update(
                {
                    "predicted_answer": predicted,
                    "timings_ms": {
                        "retrieval_ms": row["search_ms"],
                        "answer_generation_ms": (time.perf_counter() - answer_started) * 1000,
                    },
                }
            )
            return row

        with ThreadPoolExecutor(max_workers=max(1, self.config.answer_concurrency)) as executor:
            futures = [executor.submit(answer_one, index, row) for index, row in enumerate(rows) if row is not None]
            answered_rows: list[dict[str, Any] | None] = [None] * len(rows)
            for future in as_completed(futures):
                row = future.result()
                answered_rows[row["index"]] = row
        rows = answered_rows
        for row in rows:
            assert row is not None
        self._flush_outputs(run_dir, result)

        def eval_one(index: int, row: dict[str, Any]) -> dict[str, Any]:
            eval_started = time.perf_counter()
            llm_score = self._judge(eval_client, row["question"], row["gold_answer"], row["predicted_answer"], result)
            eval_ms = (time.perf_counter() - eval_started) * 1000
            timings = dict(row["timings_ms"])
            timings["eval_ms"] = eval_ms
            timings["qa_total_ms"] = timings.get("retrieval_ms", 0.0) + timings.get("answer_generation_ms", 0.0) + eval_ms
            row = dict(row)
            row.update(
                {
                    "llm_score": llm_score,
                    "f1_score": token_f1(row["predicted_answer"], row["gold_answer"]),
                    "bleu_score": sentence_bleu(row["predicted_answer"], row["gold_answer"]),
                    "timings_ms": timings,
                }
            )
            return row

        with ThreadPoolExecutor(max_workers=max(1, self.config.eval_concurrency)) as executor:
            futures = [executor.submit(eval_one, index, row) for index, row in enumerate(rows) if row is not None]
            final_rows: list[dict[str, Any] | None] = [None] * len(rows)
            for future in as_completed(futures):
                row = future.result()
                final_rows[row["index"]] = row
        rows = final_rows
        final_clean = []
        for row in rows:
            assert row is not None
            output_row = dict(row)
            output_row.pop("index", None)
            output_row.pop("search_ms", None)
            final_clean.append(output_row)
        result.search_results[search_offset:] = final_clean
        result.evaluation_metrics.extend(_evaluation_metric(row) for row in final_clean)
        self._flush_outputs(run_dir, result)

    def _judge(
        self,
        client: OpenAICompatibleChatClient,
        question: str,
        gold_answers: list[str],
        predicted: str,
        result: BenchmarkResult,
    ) -> int:
        prompt = EVAL_PROMPT.format(
            question=question,
            gold_answer="; ".join(gold_answers),
            generated_answer=predicted,
        )
        try:
            response = client.complete(prompt, max_tokens=512)
            label = parse_json_object(response.text).get("label", "WRONG")
            _trace(result, "eval", client.model, prompt, response.text, response.elapsed_ms, None)
            return 1 if str(label).upper() == "CORRECT" else 0
        except Exception as exc:
            _trace(result, "eval", client.model, prompt, "", 0.0, str(exc))
            return 0

    def _write_outputs(self, add_model: str, dataset_name: str, result: BenchmarkResult) -> None:
        run_dir = self._run_dir(add_model, dataset_name)
        self._flush_outputs(run_dir, result)

    def _run_dir(self, add_model: str, dataset_name: str) -> Path:
        return self.output_dir / _safe_name(add_model) / _safe_name(dataset_name)

    def _flush_outputs(self, run_dir: Path, result: BenchmarkResult) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        previous = _read_json_object(run_dir / "checkpoint.json")

        # Append only newly produced rows. Checkpoint offsets are committed after
        # the corresponding JSONL append, so an interrupted run can safely retry.
        add_offset = _checkpoint_offset(previous, "add_snapshot_count", run_dir / ADD_SNAPSHOT_FILE)
        _append_jsonl(run_dir / ADD_SNAPSHOT_FILE, result.add_snapshot[add_offset:])

        completed_rows = [row for row in result.search_results if "llm_score" in row]
        qa_offset = _checkpoint_offset(previous, "qa_results_count", run_dir / QA_RESULTS_FILE)
        new_rows = completed_rows[qa_offset:]
        _append_jsonl(run_dir / EVIDENCE_CATALOG_FILE, _evidence_rows(new_rows, run_dir / EVIDENCE_CATALOG_FILE))
        _append_jsonl(run_dir / QA_RESULTS_FILE, (_qa_row_for_storage(row) for row in new_rows))

        trace_offset = _checkpoint_offset(previous, "llm_trace_count", run_dir / LLM_TRACE_FILE)
        _append_jsonl(run_dir / LLM_TRACE_FILE, result.llm_trace[trace_offset:])

        # Metrics intentionally contain no retrieval evidence. The full record is
        # stored once in qa_results.jsonl and refers into evidence_catalog.jsonl.
        metrics_path = run_dir / EVALUATION_METRICS_FILE
        metrics_offset = _checkpoint_offset(previous, "evaluation_metrics_count", None)
        if not metrics_path.exists() or metrics_offset != len(result.evaluation_metrics):
            _write_json(metrics_path, result.evaluation_metrics)
        _write_json(run_dir / "score_summary_answerhistory.json", _score_summary(result.evaluation_metrics))
        _write_json(run_dir / "run_timings.json", result.timings)
        checkpoint = {
            "format_version": 2,
            "status": "completed" if result.timings.get("finished_at") else "running",
            "add_snapshot_count": len(result.add_snapshot),
            "qa_results_count": len(completed_rows),
            "search_results_count": len(completed_rows),
            "evaluation_metrics_count": len(result.evaluation_metrics),
            "llm_trace_count": len(result.llm_trace),
            "offsets": {
                ADD_SNAPSHOT_FILE: _file_size(run_dir / ADD_SNAPSHOT_FILE),
                QA_RESULTS_FILE: _file_size(run_dir / QA_RESULTS_FILE),
                EVIDENCE_CATALOG_FILE: _file_size(run_dir / EVIDENCE_CATALOG_FILE),
                EVALUATION_METRICS_FILE: _file_size(metrics_path),
                LLM_TRACE_FILE: _file_size(run_dir / LLM_TRACE_FILE),
            },
            "timings": result.timings,
        }
        _write_json(run_dir / "checkpoint.json", checkpoint)
        if result.timings.get("finished_at"):
            _write_legacy_aliases(run_dir)


def run_default_benchmark(
    data_root: str | Path,
    output_dir: str | Path,
    prompt_dir: str | Path = "prompts",
    max_conversations: int = 3,
    max_units: int | None = None,
    max_questions: int | None = None,
    models: list[str] | None = None,
    env_path: str | Path = ".env",
    search_mode: str = "vector",
    datasets: list[str] | None = None,
    force_restart: bool = False,
) -> list[dict[str, Any]]:
    config = V6Config.from_env(env_path)
    runner = BucketBenchmarkRunner(config=config, prompt_dir=prompt_dir, output_dir=output_dir, search_mode=search_mode)
    selected_models = models or config.add_models
    summaries = []
    for dataset_name in (datasets or list(DEFAULT_DATASETS)):
        dataset_path = Path(data_root) / dataset_name
        for add_model in selected_models:
            result = runner.run_path(
                dataset_path=dataset_path,
                add_model=add_model,
                max_conversations=max_conversations,
                max_units=max_units,
                max_questions=max_questions,
                force_restart=force_restart,
            )
            summaries.append(
                {
                    "dataset": dataset_name,
                    "add_model": add_model,
                    "summary": _score_summary(result.evaluation_metrics),
                }
            )
    return summaries


def strip_mcq_options(question: str) -> str:
    """Remove A/B/C... option lines and MCQ hint lines so the model answers in NL."""
    kept: list[str] = []
    for line in (question or "").splitlines():
        stripped = line.strip()
        if not stripped:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _MCQ_OPTION_RE.match(stripped):
            continue
        if _MCQ_HINT_RE.search(stripped):
            continue
        kept.append(line.rstrip())
    return "\n".join(kept).strip()


def flatten_store_for_downstream(store: MemoryStore) -> list[dict[str, Any]]:
    rows = []
    for parent in store.memories:
        for child in parent.data.content:
            source_ids = list(child.source_ids)
            sources = [store.sources[source_id].to_dict() for source_id in source_ids if source_id in store.sources]
            primary = sources[0] if sources else None
            rows.append(
                {
                    "id": child.id,
                    "parent_id": parent.id,
                    "bucket_type": parent.data.bucket_type,
                    "bucket_key": parent.data.bucket_key,
                    "text": child.text,
                    "source_ids": source_ids,
                    "source_id": child.source_id,
                    "anchor_time": child.anchor_time,
                    "resolved_time": child.resolved_time,
                    "source": primary,
                    "sources": sources,
                    "kind": "memory",
                }
            )
    return rows


def _source_candidates_from_memories(memories: list[dict[str, Any]], store: MemoryStore) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for memory in memories:
        source_ids = memory.get("source_ids") or ([memory["source_id"]] if memory.get("source_id") else [])
        for source_id in source_ids:
            source_id = str(source_id)
            if source_id in seen:
                continue
            seen.add(source_id)
            source = store.sources.get(source_id)
            if source is None:
                continue
            rows.append(
                {
                    "id": f"source::{source_id}",
                    "kind": "source",
                    "source_id": source_id,
                    "source_ids": [source_id],
                    "text": source.text,
                    "bucket_type": "source",
                    "bucket_key": source.role,
                    "source": source.to_dict(),
                    "sources": [source.to_dict()],
                    "anchor_time": "UNKNOWN",
                    "resolved_time": "UNKNOWN",
                }
            )
    return rows


def _session_key_from_source(source: Any) -> str:
    session_id = getattr(source, "session_id", None)
    if session_id:
        return str(session_id)
    return _session_key_from_source_id(source.id)


def _session_key_from_source_id(source_id: str) -> str:
    text = str(source_id)
    if ":" in text:
        return text.split(":", 1)[0]
    return text


def _session_date_map(conversation: AdaptedConversation) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for unit in conversation.units:
        date_time = unit.metadata.get("date_time") or unit.metadata.get("start_time")
        if not date_time:
            continue
        mapping[str(unit.unit_id)] = str(date_time)
        digits = "".join(char for char in str(unit.unit_id) if char.isdigit())
        if digits:
            mapping[f"D{digits}"] = str(date_time)
            mapping[f"S{digits}"] = str(date_time)
    return mapping


def _build_session_rows(
    sessions_by_key: dict[str, list[Any]],
    touched: set[str],
    session_dates: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    date_map = session_dates or {}
    rows: list[dict[str, Any]] = []
    for session_id in sorted(touched, key=lambda value: (len(value), value)):
        messages = sessions_by_key.get(session_id) or []
        if not messages:
            continue
        messages = sorted(messages, key=lambda item: (item.turn, item.id))
        session_date = date_map.get(session_id, "UNKNOWN")
        lines = [f"{message.role}: {message.text}" for message in messages]
        text = "\n".join(lines)
        if session_date != "UNKNOWN":
            text = f"session_date: {session_date}\n{text}"
        source_ids = [message.id for message in messages]
        rows.append(
            {
                "id": f"session::{session_id}",
                "kind": "session",
                "session_id": session_id,
                "session_date": session_date,
                "source_id": session_id,
                "source_ids": source_ids,
                "text": text,
                "bucket_type": "session",
                "bucket_key": session_id,
                "source": {
                    "id": session_id,
                    "turn": messages[0].turn,
                    "role": "session",
                    "text": text,
                    "date_time": session_date,
                },
                "sources": [message.to_dict() for message in messages],
                "anchor_time": session_date if session_date != "UNKNOWN" else "UNKNOWN",
                "resolved_time": "UNKNOWN",
            }
        )
    return rows


def _sessions_by_key(store: MemoryStore) -> dict[str, list[Any]]:
    sessions_by_key: dict[str, list[Any]] = {}
    for source in store.sources.values():
        key = _session_key_from_source(source)
        sessions_by_key.setdefault(key, []).append(source)
    return sessions_by_key


def _session_candidates_from_memories(
    memories: list[dict[str, Any]],
    store: MemoryStore,
    session_dates: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    sessions_by_key = _sessions_by_key(store)
    touched: set[str] = set()
    for memory in memories:
        source_ids = memory.get("source_ids") or ([memory["source_id"]] if memory.get("source_id") else [])
        for source_id in source_ids:
            source = store.sources.get(str(source_id))
            if source is None:
                continue
            touched.add(_session_key_from_source(source))
    return _build_session_rows(sessions_by_key, touched, session_dates=session_dates)


def _all_session_candidates(
    store: MemoryStore,
    session_dates: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    sessions_by_key = _sessions_by_key(store)
    return _build_session_rows(sessions_by_key, set(sessions_by_key), session_dates=session_dates)


def _combine_memory_and_source_items(
    memories: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    for item in memories:
        row = dict(item)
        row.setdefault("kind", "memory")
        combined.append(row)
    for item in sources:
        row = dict(item)
        row.setdefault("kind", "source")
        combined.append(row)
    return combined


def _source_messages(unit: AdaptedUnit) -> list[SourceMessage]:
    return [
        SourceMessage(
            id=message.source_id,
            turn=_turn_number(unit),
            role=message.speaker,  # type: ignore[arg-type]
            text=message.text,
            session_id=str(unit.unit_id),
        )
        for message in unit.messages
    ]


def _turn_number(unit: AdaptedUnit) -> int:
    value = unit.metadata.get("turn")
    if isinstance(value, int):
        return value
    digits = "".join(char for char in unit.unit_id if char.isdigit())
    return int(digits) if digits else 0


def _format_answer_history(items: list[dict[str, Any]]) -> str:
    lines = []
    for item in items:
        kind = item.get("kind", "memory")
        source = item.get("source") or {}
        source_ids = item.get("source_ids") or ([item["source_id"]] if item.get("source_id") else [])
        if kind == "session":
            session_date = item.get("session_date") or source.get("date_time") or "UNKNOWN"
            lines.append(
                "- "
                f"[SESSION {item.get('session_id') or item.get('source_id')}] "
                f"(session_date={session_date}, {len(source_ids)} utterances)\n{item.get('text', '')}"
            )
        elif kind == "source":
            lines.append(
                "- "
                f"[SOURCE {item.get('source_id')}] ({source.get('role', item.get('bucket_key', 'utterance'))}) "
                f"{item.get('text', '')}"
            )
        else:
            lines.append(
                "- "
                f"[MEMORY {item['id']}] ({item['bucket_type']}:{item['bucket_key']}) {item['text']} "
                f"(source_ids={source_ids}, anchor_time={item.get('anchor_time', 'UNKNOWN')}, "
                f"resolved_time={item.get('resolved_time', 'UNKNOWN')}, source_text={source.get('text', '')})"
            )
    return "\n".join(lines)



def _trace(
    result: BenchmarkResult,
    stage: str,
    model: str,
    prompt: str,
    output: str,
    elapsed_ms: float,
    error: str | None,
) -> None:
    result.llm_trace.append(
        {
            "stage": stage,
            "model": model,
            "prompt": prompt,
            "output": output,
            "elapsed_ms": elapsed_ms,
            "error": error,
        }
    )


def read_result_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read either legacy JSON arrays or the JSONL artifacts written by v2."""
    output_path = Path(path)
    text = output_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, list):
        return data
    # A one-row JSONL file is also valid JSON by itself. Treat it as one record
    # so a one-question smoke run remains resumable.
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"expected JSON rows in {output_path}")


def is_completed_run(run_dir: str | Path) -> bool:
    """Return true for both v1 and v2 checkpoints that were finalized."""
    checkpoint = _read_json_object(Path(run_dir) / "checkpoint.json")
    return checkpoint.get("status") == "completed" or bool(checkpoint.get("timings", {}).get("finished_at"))


def _artifact_read_path(run_dir: Path, canonical_name: str, legacy_name: str | None = None) -> Path | None:
    canonical = run_dir / canonical_name
    if canonical.exists():
        return canonical
    legacy = run_dir / legacy_name if legacy_name else None
    return legacy if legacy and legacy.exists() else None


def _load_persisted_result(run_dir: Path) -> BenchmarkResult:
    """Hydrate durable state so a retry appends after, rather than before, it."""
    snapshots_path = _artifact_read_path(run_dir, ADD_SNAPSHOT_FILE, "add_snapshot.json")
    qa_path = _artifact_read_path(run_dir, QA_RESULTS_FILE, "search_results_answerhistory.json")
    metrics_path = _artifact_read_path(run_dir, EVALUATION_METRICS_FILE, "evaluation_metrics_answerhistory.json")
    trace_path = run_dir / LLM_TRACE_FILE
    checkpoint = _read_json_object(run_dir / "checkpoint.json")
    try:
        snapshots = read_result_rows(snapshots_path) if snapshots_path else []
        qa_rows = read_qa_rows(qa_path) if qa_path else []
        metrics = read_result_rows(metrics_path) if metrics_path else []
        traces = read_result_rows(trace_path) if trace_path.exists() else []
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot resume corrupted run artifacts in {run_dir}: {exc}") from exc
    return BenchmarkResult(
        add_snapshot=snapshots,
        search_results=qa_rows,
        evaluation_metrics=metrics,
        llm_trace=traces,
        timings=dict(checkpoint.get("timings", {})),
    )


def _stored_final_store(snapshots: list[dict[str, Any]], conversation_id: str) -> MemoryStore | None:
    for row in reversed(snapshots):
        if row.get("conversation_id") == conversation_id and row.get("type") in {"final_store", "reused_final_store"}:
            store_data = row.get("store")
            if isinstance(store_data, dict):
                return MemoryStore.from_dict(store_data)
    return None


def _conversation_qa_completed(
    metrics: list[dict[str, Any]], conversation: AdaptedConversation, max_questions: int | None
) -> bool:
    questions = conversation.questions[:max_questions] if max_questions else conversation.questions
    expected = {f"{conversation.conversation_id}:{index}" for index, _ in enumerate(questions)}
    completed = {str(row.get("question_id")) for row in metrics if row.get("conversation_id") == conversation.conversation_id}
    return bool(expected) and expected.issubset(completed)


def _discard_unfinished_add_progress(result: BenchmarkResult, run_dir: Path) -> None:
    completed_ids = {
        str(row.get("conversation_id"))
        for row in result.add_snapshot
        if row.get("type") in {"final_store", "reused_final_store"} and isinstance(row.get("store"), dict)
    }
    unfinished_ids = {
        str(row.get("conversation_id"))
        for row in result.add_snapshot
        if row.get("conversation_id") and str(row.get("conversation_id")) not in completed_ids
    }
    if not unfinished_ids:
        return
    result.add_snapshot = [
        row for row in result.add_snapshot if str(row.get("conversation_id")) not in unfinished_ids
    ]
    # The summaries alone cannot recreate the pre-crash store. Rewrite just this
    # compact JSONL and let the unfinished conversation regenerate cleanly.
    _replace_jsonl(run_dir / ADD_SNAPSHOT_FILE, result.add_snapshot)
    result.timings["discarded_incomplete_add_conversations"] = sorted(unfinished_ids)


def reset_run_artifacts(run_dir: str | Path) -> None:
    """Remove only generated files inside one explicit run directory."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return
    for child in run_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def read_qa_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load QA rows and hydrate their evidence when the v2 catalog is present."""
    output_path = Path(path)
    rows = read_result_rows(output_path)
    catalog_path = output_path.parent / EVIDENCE_CATALOG_FILE
    if not catalog_path.exists():
        return rows
    catalog = {
        str(item["evidence_id"]): item["item"]
        for item in read_result_rows(catalog_path)
        if item.get("evidence_id") and isinstance(item.get("item"), dict)
    }
    for row in rows:
        if "selected_memories" not in row and row.get("selected_evidence_ids"):
            row["selected_memories"] = [
                catalog[evidence_id]
                for evidence_id in row["selected_evidence_ids"]
                if evidence_id in catalog
            ]
    return rows


def _evaluation_metric(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": row["question_id"],
        "dataset": row["dataset"],
        "conversation_id": row["conversation_id"],
        "llm_score": row["llm_score"],
        "f1_score": row["f1_score"],
        "bleu_score": row["bleu_score"],
        "timings_ms": row["timings_ms"],
    }


def _evidence_id(row: dict[str, Any], item: dict[str, Any]) -> str:
    return "::".join((str(row["dataset"]), str(row["conversation_id"]), str(item["id"])))


def _evidence_rows(rows: list[dict[str, Any]], catalog_path: Path) -> list[dict[str, Any]]:
    known_ids: set[str] = set()
    if catalog_path.exists():
        for catalog_row in read_result_rows(catalog_path):
            evidence_id = catalog_row.get("evidence_id")
            if evidence_id:
                known_ids.add(str(evidence_id))
    rows_to_write: list[dict[str, Any]] = []
    for row in rows:
        for item in row.get("selected_memories", []):
            evidence_id = _evidence_id(row, item)
            if evidence_id in known_ids:
                continue
            known_ids.add(evidence_id)
            rows_to_write.append({"evidence_id": evidence_id, "item": item})
    return rows_to_write


def _qa_row_for_storage(row: dict[str, Any]) -> dict[str, Any]:
    stored = dict(row)
    selected = stored.pop("selected_memories", [])
    stored["selected_evidence_ids"] = [_evidence_id(row, item) for item in selected]
    return stored


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _checkpoint_offset(checkpoint: dict[str, Any], key: str, path: Path | None) -> int:
    if path is not None and not path.exists():
        return 0
    value = checkpoint.get(key, 0)
    return value if isinstance(value, int) and value >= 0 else 0


def _append_jsonl(path: Path, rows: Any) -> None:
    pending = list(rows)
    if not pending:
        return
    with path.open("a", encoding="utf-8") as handle:
        for row in pending:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _replace_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically rewrite a compact JSONL artifact during resume repair only."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _write_legacy_aliases(run_dir: Path) -> None:
    for legacy_name, target_name in _LEGACY_ALIASES.items():
        target = run_dir / target_name
        if not target.exists():
            continue
        alias = run_dir / legacy_name
        temporary = alias.with_name(f".{alias.name}.link-tmp")
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(target_name)
        os.replace(temporary, alias)


def _write_json(path: Path, data: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


def _score_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "llm_accuracy": 0.0, "avg_f1": 0.0, "avg_bleu": 0.0}
    return {
        "count": len(rows),
        "llm_accuracy": sum(row["llm_score"] for row in rows) / len(rows),
        "avg_f1": sum(row["f1_score"] for row in rows) / len(rows),
        "avg_bleu": sum(row["bleu_score"] for row in rows) / len(rows),
    }


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def _dedupe_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped = []
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _attach_time_fields(operation: MemoryRecord, unit: AdaptedUnit) -> None:
    anchor_time = anchor_time_from_unit(unit)
    for child in operation.data.content:
        if anchor_time != "UNKNOWN":
            child.anchor_time = anchor_time
        child.resolved_time = resolved_time_from_text(child.text, child.anchor_time)
