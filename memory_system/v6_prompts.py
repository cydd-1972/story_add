from __future__ import annotations

import json
from typing import Any

from .source_adapters import AdaptedUnit

ADD_PROMPT = """You are a memory writing assistant.

Task:
Extract durable memories from the current dialogue session and update the existing memory list.

Input fields:
- speaker_a / speaker_b identify the conversation participants.
- old_memory_json is the current memory list.
- history_sessions_json contains recent prior sessions for reference resolution only.
- current_session_json contains the latest session. Every message has source_id; every new or updated memory must cite one or more exact source_ids from current_session_json.

Output only JSON:
{
  "items": [
    {
      "operation": "ADD",
      "id": "temporary_or_new_id",
      "text": "concise memory",
      "source_ids": ["D1:5"],
      "anchor_time": "date/time if known or UNKNOWN",
      "type": "fact|preference|event|profile|summary"
    },
    {
      "operation": "UPDATE",
      "target_id": "existing_memory_id",
      "merged_text": "updated concise memory",
      "source_ids": ["D1:5"],
      "anchor_time": "date/time if known or UNKNOWN",
      "type": "fact|preference|event|profile|summary"
    },
    {"operation": "NONE"}
  ]
}

Rules:
- Store only information directly supported by current_session_json.
- Use history_sessions_json only for resolving references.
- Preserve uncertainty.
- Do not store hypothetical, imagined, or unsupported claims as facts.
- Do not duplicate an old memory; UPDATE it if the current session revises or extends it.
- Keep each memory self-contained.

speaker_a: {speaker_a}
speaker_b: {speaker_b}

old_memory_json:
{old_memory_json}

history_sessions_json:
{history_sessions_json}

current_session_json:
{current_session_json}
"""

SEARCH_PROMPT = """Select memory IDs for the question.

Requirements:
- Select at most {top_k} entries.
- Return exactly one minified JSON object: {{"ids":["memory_id_1","memory_id_2"]}}
- Every id must come from the memory list below.
- If nothing is relevant, return {{"ids": []}}.
- No Markdown. No explanation. No comments. No extra keys.
- Do not copy memory text into the output.
- Prefer 1 to 3 IDs. Use 4 or 5 only when all are directly necessary.
- Do not select broadly related memories. Select only memories that directly answer the exact question slot.

Question:
{question}

Memory list:
{memory_list}
"""

ANSWER_PROMPT = """You are an intelligent assistant. Answer the question using only the provided memory and session evidence.

# CONTEXT:
You have access to retrieved memories and/or full dialogue sessions. Use only this evidence.

--- MEMORY HISTORY ---
{memory_history}
--- END OF HISTORY ---

Question: {question}

Rules:
- Output only the final answer.
- Your entire response must be the answer itself; never restate the question or say what you need to do.
- Do not include explanations, reasoning, markdown, or introductory phrases.
- Keep the answer to one short line unless the question explicitly asks for a list.
- For list questions, return comma-separated items.
- Return the smallest answer that satisfies the exact question.
- Do not list every related memory; include only items matching the question's requested slot.
- Prefer SESSION evidence for exact wording, quotes, and event details. Prefer MEMORY for durable profile facts.
- For multiple-choice questions, output the choice as `(X)` where X is the selected option letter, and the answer must match one of the given options.
- Each memory may include anchor_time and resolved_time. Sessions may include session_date / date_time.
- For TIME questions (when / how long ago / which day / which week / which month):
  - Prefer resolved_time when it is not UNKNOWN.
  - Otherwise convert relative expressions using the session_date or anchor_time as the reference date.
  - Examples: if session_date is 25 May 2023 and text says "last Saturday", answer 20 May 2023; if text says "yesterday", answer the day before session_date; if text says "last week", give the corresponding calendar week or date range.
  - Output an absolute date or date range whenever possible. Do NOT answer with only "last week", "last Saturday", "yesterday", or "next month".
  - Do not answer "Unknown" when session_date/anchor_time plus a clear relative expression supports an absolute date.
- If the answer is not supported by the provided evidence, answer "Unknown".

Answer:
"""

ANSWER_PROMPT_NL = """You are an intelligent assistant. Answer the question using only the provided memory and session evidence.

# CONTEXT:
You have access to retrieved memories and/or full dialogue sessions. Use only this evidence.

--- MEMORY HISTORY ---
{memory_history}
--- END OF HISTORY ---

Question: {question}

Rules:
- Output only the final answer in natural language.
- Your entire response must be the answer itself; never restate the question or say what you need to do.
- Do not include explanations, reasoning, markdown, or introductory phrases.
- Keep the answer to one short line unless the question explicitly asks for a list.
- For list questions, return comma-separated items.
- Return the smallest answer that satisfies the exact question.
- Do not invent multiple-choice letters such as (A)/(B); answer with the factual content itself.
- Prefer SESSION evidence for exact wording, quotes, and event details. Prefer MEMORY for durable profile facts.
- Each memory may include anchor_time and resolved_time. Sessions may include session_date / date_time.
- For TIME questions (when / how long ago / which day / which week / which month):
  - Prefer resolved_time when it is not UNKNOWN.
  - Otherwise convert relative expressions using the session_date or anchor_time as the reference date.
  - Output an absolute date or date range whenever possible.
- If the answer is not supported by the provided evidence, answer "Unknown".

Answer:
"""

EVAL_PROMPT = """Your task is to label an answer as 'CORRECT' or 'WRONG' given:
(1) a question,
(2) a gold (ground truth) answer,
(3) a generated answer.

Core principle - Inclusion + Non-contradiction
- Be GENEROUS: if the generated answer clearly includes the gold's key content and does not contradict it, mark CORRECT.
- Mark WRONG only when the generated answer does not include the gold's content, changes it, or contradicts it.

Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

Just return the label CORRECT or WRONG in a json format with the key as "label":
{{"label": "CORRECT" or "WRONG"}}
"""


def build_add_prompt(
    speaker_a: str,
    speaker_b: str,
    memory: list[dict[str, Any]],
    history_sessions: list[AdaptedUnit],
    current_session: AdaptedUnit,
) -> str:
    return ADD_PROMPT.format(
        speaker_a=speaker_a,
        speaker_b=speaker_b,
        old_memory_json=json.dumps(memory, ensure_ascii=False, indent=2),
        history_sessions_json=json.dumps([unit.to_dict() for unit in history_sessions], ensure_ascii=False, indent=2),
        current_session_json=json.dumps(current_session.to_dict(), ensure_ascii=False, indent=2),
    )


def format_memory_list(memory: list[dict[str, Any]]) -> str:
    return json.dumps(
        [
            {
                "id": item.get("id"),
                "text": item.get("text"),
                "anchor_time": item.get("anchor_time", "UNKNOWN"),
                "type": item.get("type", "fact"),
            }
            for item in memory
        ],
        ensure_ascii=False,
        indent=2,
    )


def format_memory_history(memory: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- [{item.get('id')}] {item.get('text')} (source_ids={item.get('source_ids', [])}, anchor_time={item.get('anchor_time', 'UNKNOWN')})"
        for item in memory
    )
