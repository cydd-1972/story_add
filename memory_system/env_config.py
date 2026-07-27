from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class V6Config:
    add_api_key: str
    add_api_base: str
    add_models: list[str]
    search_answer_api_key: str
    search_answer_api_base: str
    search_model: str
    answer_model: str
    evaluator_api_key: str
    evaluator_api_base: str
    evaluator_model: str
    embedding_api_key: str
    embedding_api_base: str
    embedding_model: str
    embedding_dimensions: int
    search_top_k: int = 30
    search_source_top_k: int = 30
    search_source_unit: str = "utterance"
    answer_include_memory: bool = True
    retrieval: str = "dense"
    answer_strip_mcq: bool = False
    search_per_bucket_top_k: int = 20
    add_history_window: int = 2
    search_concurrency: int = 4
    answer_concurrency: int = 4
    eval_concurrency: int = 4

    @classmethod
    def from_env(cls, path: str | Path = ".env") -> "V6Config":
        load_env(path)
        source_unit = (os.getenv("V6_SEARCH_SOURCE_UNIT") or "utterance").strip().lower()
        if source_unit not in {"utterance", "session", "raw_session"}:
            raise RuntimeError("V6_SEARCH_SOURCE_UNIT must be 'utterance', 'session', or 'raw_session'")
        retrieval = (os.getenv("V6_RETRIEVAL") or "dense").strip().lower()
        if retrieval not in {"dense", "sparse"}:
            raise RuntimeError("V6_RETRIEVAL must be 'dense' or 'sparse'")
        return cls(
            add_api_key=_first_env("ADD_API_KEY", "SEARCH_ANSWER_API_KEY"),
            add_api_base=_first_env("ADD_API_BASE", "SEARCH_ANSWER_API_BASE"),
            add_models=[item.strip() for item in os.getenv("ADD_MODELS", "gpt-4o-mini").split(",") if item.strip()],
            search_answer_api_key=_required("SEARCH_ANSWER_API_KEY"),
            search_answer_api_base=_required("SEARCH_ANSWER_API_BASE"),
            search_model=os.getenv("SEARCH_MODEL", "gpt-4o-mini"),
            answer_model=os.getenv("ANSWER_MODEL", "gpt-4o-mini"),
            evaluator_api_key=_required("EVALUATOR_API_KEY"),
            evaluator_api_base=_required("EVALUATOR_API_BASE"),
            evaluator_model=os.getenv("EVALUATOR_MODEL", "Qwen/Qwen3-14B"),
            embedding_api_key=_first_env("OPENAI_EMBEDDING_API_KEY", "EMBEDDING_API_KEY", "SEARCH_ANSWER_API_KEY"),
            embedding_api_base=_first_env("OPENAI_EMBEDDING_API_BASE", "EMBEDDING_API_BASE", "SEARCH_ANSWER_API_BASE"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dimensions=int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS") or os.getenv("EMBEDDING_DIMENSIONS", "0")),
            search_top_k=int(os.getenv("V6_SEARCH_TOP_K", "30")),
            search_source_top_k=int(os.getenv("V6_SEARCH_SOURCE_TOP_K", "30")),
            search_source_unit=source_unit,
            answer_include_memory=_env_bool("V6_ANSWER_INCLUDE_MEMORY", True),
            retrieval=retrieval,
            answer_strip_mcq=_env_bool("V6_ANSWER_STRIP_MCQ", False),
            search_per_bucket_top_k=int(os.getenv("V6_SEARCH_PER_BUCKET_TOP_K", "20")),
            add_history_window=int(os.getenv("V6_ADD_HISTORY_WINDOW", "2")),
            search_concurrency=int(os.getenv("V6_SEARCH_CONCURRENCY") or os.getenv("V6_DOWNSTREAM_CONCURRENCY", "4")),
            answer_concurrency=int(os.getenv("V6_ANSWER_CONCURRENCY") or os.getenv("V6_DOWNSTREAM_CONCURRENCY", "4")),
            eval_concurrency=int(os.getenv("V6_EVAL_CONCURRENCY") or os.getenv("V6_DOWNSTREAM_CONCURRENCY", "4")),
        )


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"missing required env var: {name}")
    return value


def _first_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}
