from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class LocalVLLMWriter:
    def __init__(self, model_path: str | Path, *, tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.90, max_model_len: int | None = None, max_tokens: int = 4096, dtype: str = "auto", trust_remote_code: bool = True, enforce_eager: bool = False) -> None:
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError("Local vLLM writing requires vllm, torch, and transformers; install requirements-vllm.txt") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
        kwargs: dict[str, Any] = {"model": str(model_path), "tensor_parallel_size": tensor_parallel_size, "gpu_memory_utilization": gpu_memory_utilization, "dtype": dtype, "trust_remote_code": trust_remote_code, "enforce_eager": enforce_eager}
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        self.llm = LLM(**kwargs)
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens, skip_special_tokens=True)

    def complete(self, system_prompt: str, user_content: str) -> str:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
        try:
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = self.llm.generate([rendered], self.sampling_params)
        if not outputs or not outputs[0].outputs:
            raise RuntimeError("vLLM returned no writer output")
        return outputs[0].outputs[0].text.strip()


def parse_facts(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value, _ = json.JSONDecoder().raw_decode(text)
    if not isinstance(value, dict) or not isinstance(value.get("facts"), list):
        raise ValueError("writer output must be an object with a facts array")
    return value
