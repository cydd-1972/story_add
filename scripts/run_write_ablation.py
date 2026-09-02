from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_system.benchmark_runner import (
    BenchmarkResult,
    BucketBenchmarkRunner,
    _load_persisted_result,
    is_completed_run,
    read_result_rows,
    reset_run_artifacts,
)
from memory_system.env_config import V6Config, load_env
from memory_system.llm_client import OpenAICompatibleChatClient
from memory_system.semantic import OpenAICompatibleEmbeddingClient
from memory_system.source_adapters import AdaptedConversation, adapter_for_path
from memory_system.store import MemoryStore

DEFAULT_BUCKETS = ("person", "location", "event", "item")
QA_MODES = ("memory_only", "mem_session", "session_via_mem")
MODE_SPECS = {
    "memory_only": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": "0",
        "V6_SEARCH_SOURCE_UNIT": "utterance",
        "V6_ANSWER_INCLUDE_MEMORY": "1",
    },
    "mem_session": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": None,
        "V6_SEARCH_SOURCE_UNIT": "session",
        "V6_ANSWER_INCLUDE_MEMORY": "1",
    },
    "session_via_mem": {
        "V6_SEARCH_TOP_K": None,
        "V6_SEARCH_SOURCE_TOP_K": None,
        "V6_SEARCH_SOURCE_UNIT": "session",
        "V6_ANSWER_INCLUDE_MEMORY": "0",
    },
}

JOBS = {
    "locomo_conv1": {
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 0,
        "strip_mcq": False,
    },
    "locomo_conv2": {
        "dataset": "test_data/locomo_refined.json",
        "conversation_index": 1,
        "strip_mcq": False,
    },
    "halumem_user0": {
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 0,
        "strip_mcq": False,
    },
    "halumem_user1": {
        "dataset": "test_data/HaluMem-Medium.jsonl",
        "conversation_index": 1,
        "strip_mcq": False,
    },
    "story_trace1": {
        "dataset": "trace_qa_new/trace1_final.json",
        "conversation_index": 0,
        "strip_mcq": True,
    },
    "story_trace3": {
        "dataset": "trace_qa_new/trace3_final.json",
        "conversation_index": 0,
        "strip_mcq": True,
    },
    "story_trace5": {
        "dataset": "trace_qa_new/trace5_final.json",
        "conversation_index": 0,
        "strip_mcq": True,
    },
    "story_trace6": {
        "dataset": "trace_qa_new/trace6_final.json",
        "conversation_index": 0,
        "strip_mcq": True,
    },
}

COMMON_QA_OVERLAY = """

## Experimental QA-friendly write contract

If this bucket has no directly supported information in `<current_turn>`, return a
valid no-op operation with `content: []`.

Prefer recall over prettiness: save every directly supported fact that could answer
a later who/what/when/where/which/yes-no question. Do not drop short facts merely
because they are one-off. Keep each child atomic; one child should answer one
possible question.

Each child `text` should start with compact retrieval tags before the prose:
`[fact_type=...] [subject=...] [attribute=...] [value=...] [time=...] :: ...`.
Use `UNKNOWN` for missing tag values. The prose after `::` must remain natural,
short, and self-contained. Keep exact names and important source wording.
""".strip()

SCHEME_OVERLAYS = {
    "atomic_cards": """
Focus: high-recall atomic QA evidence cards.

Allowed fact_type values: `atomic_episode`, `profile_attribute`, `state_change`,
`plan_or_intent`, `preference`, `relationship`, `negative_fact`, `list_membership`.
Write concrete verb-object facts such as researched X, visited Y, attended Z,
bought X, likes/dislikes Y, plans X, changed from A to B. Avoid broad abstraction
when the source contains a specific object or phrase.
""".strip(),
    "timeline_state": """
Focus: current-state and temporal reasoning.

Represent changing attributes as timeline facts with `fact_type=state_change`,
`attribute`, `value`, and `time`. For questions that may ask "as of DATE", preserve
the old value if it remains historically true and add a new dated state rather than
merging away the transition. When text contains relative time, copy the relative
phrase in prose and include the best absolute date/month/year in the `time` tag
when derivable from current_turn metadata.
""".strip(),
    "negation_lists": """
Focus: negative premises and complete sets.

Always write explicit negations (`no partner`, `does not have`, `did not`,
`dislikes`, `not a member`) as `fact_type=negative_fact` instead of omitting them.
For enumerable facts such as visited cities, pets, bands, schools, jobs, symptoms,
choices, or names, maintain one `fact_type=list_membership` child per attribute
whose value is the full known set. On update, union new members with still-valid
existing members and keep all supporting source_ids.
""".strip(),
    "evidence_dense": """
Focus: dense-retrieval-friendly evidence snippets.

Make the searchable words match likely questions: include subject aliases, the
main verb, direct object, date/place if stated, and any exact phrase the question
may reuse. Prefer several short children over one compressed profile line. Do not
replace concrete source details with recommendations or generic categories.
""".strip(),
    "qa_capability_4bucket": """
Focus: use the four existing bucket names as QA capability lanes.

- person: profile, relationships, preferences, negative person facts, and changing
  person states.
- event: dated timeline facts, relative-time events, plans, cancellations, causes,
  outcomes, and atomic episodes not better owned by a place.
- location: visits and facts where the place is central to the answer.
- item: list/set facts, organizations, objects, activities, and miscellaneous exact
  evidence cards that would otherwise be lost.

It is acceptable for item to store non-physical concepts when that improves QA
recall, but the child text must make the entity type clear.
""".strip(),
}

CAPABILITY_BUCKETS = (
    "profile",
    "timeline",
    "preference",
    "relationship",
    "evidence",
    "list",
)

CAPABILITY_BUCKET_DESCRIPTIONS = {
    "profile": "stable identity, background, occupation, education, durable goals, and long-lived attributes",
    "timeline": "dated events, relative-time events, plans, status changes, cancellations, and as-of states",
    "preference": "likes, dislikes, habits, interests, attitudes, preference changes, and recommendations explicitly accepted",
    "relationship": "family, partner, friendship, membership, social ties, and explicit relationship negations",
    "evidence": "short atomic evidence cards for concrete dialogue facts that may be asked later",
    "list": "complete persistent set/list facts such as visited cities, pets, bands, organizations, and symptoms",
}

REFINEMENT_V1_BUCKET_RULES = {
    "profile": (
        "Accept only a stable name, identity, occupation, education, background, durable ability, or durable goal. "
        "Reject current location, current possession, actions, events, temporary states, guesses, and all facts owned by another bucket. "
        "Allowed kind: profile."
    ),
    "timeline": (
        "Accept a dated/ordered event, plan, attempt, cancellation, outcome, or explicit change of state, belief, knowledge, location, preference, profile, or relationship. "
        "Use current_state only when current_turn explicitly updates/resolves a previous value; a first mention of a name, occupation, possession, location, fact, or event is not a current_state. "
        "Use transition only for an explicit before-to-after change and attempt only for an attempted action plus its response/outcome. Reject timeless stable facts and ordinary statements with no event/change. "
        "Allowed kind: current_state, transition, event, plan, attempt."
    ),
    "preference": (
        "Accept only an explicit like, dislike, interest, attitude, or recurring habit. "
        "Reject one-time choices/actions, plans, advice, factual opinions, observations, and unaccepted recommendations. "
        "Allowed kind: preference, habit."
    ),
    "relationship": (
        "Accept only an explicit family, friendship, partner, professional, or group-membership edge between named entities. "
        "Reject co-occurrence, conversation, transaction, knowing/mentioning someone, and vague claims that some relationship exists. "
        "Allowed kind: relationship."
    ),
    "evidence": (
        "Accept only a concrete question-worthy undated residual action, observation, object detail, attributed statement, or rule that no other bucket owns. "
        "Reject atmosphere, gestures without consequence, stable profile facts, dated/ordered events, and paraphrases of another bucket's fact. "
        "Allowed kind: evidence, observation, rule."
    ),
    "list": (
        "Accept only an explicitly enumerable persistent set with at least two members, or an update adding/removing a member from a retrieved canonical set. "
        "Reject attributes of one object, character names merely mentioned, dialogue choices/options, scene objects, event steps, and a single visited place. "
        "Allowed kind: list."
    ),
}

SCHEMES = {
    "minimal_freeform": {
        "bucket_types": ("memory",),
        "description": "one unconstrained memory response per conversation unit; no model-facing buckets or schema",
        "kind": "freeform",
    },
    "contextual_freeform": {
        "bucket_types": ("memory",),
        "description": "freeform memory with authorized offline benchmark context; no model-facing buckets or schema",
        "kind": "freeform_contextual",
    },
    "baseline_4bucket": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "current prompts unchanged; control run",
        "kind": "baseline",
    },
    "atomic_cards": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "four buckets plus atomic QA card text tags",
        "kind": "overlay",
    },
    "timeline_state": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "four buckets optimized for state timelines and relative time",
        "kind": "overlay",
    },
    "negation_lists": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "four buckets optimized for explicit negation and set/list union",
        "kind": "overlay",
    },
    "evidence_dense": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "four buckets optimized for dense-retrieval keyword evidence snippets",
        "kind": "overlay",
    },
    "qa_capability_4bucket": {
        "bucket_types": DEFAULT_BUCKETS,
        "description": "same four bucket labels repurposed as QA capability lanes",
        "kind": "overlay",
    },
    "capability_6bucket": {
        "bucket_types": CAPABILITY_BUCKETS,
        "description": "six explicit QA capability buckets: profile/timeline/preference/relationship/evidence/list",
        "kind": "capability",
    },
    "refine_v1_owner_state": {
        "bucket_types": CAPABILITY_BUCKETS,
        "description": "one coordinated writer routes atomic facts to six exclusive owners with explicit state/version semantics",
        "kind": "coordinated_v1",
    },
    "refine_v2_coverage_chain": {
        "bucket_types": CAPABILITY_BUCKETS,
        "description": "coordinated owner routing plus lossless proposition coverage, dated versions, and multi-hop premises",
        "kind": "coordinated_v2",
    },
}


@dataclass
class LoadedJob:
    name: str
    conversation: AdaptedConversation
    conversation_index: int
    dataset_path: Path
    strip_mcq: bool


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run write-side ablations with gpt-4o-mini Add, dense retrieval, and unchanged downstream QA/eval."
    )
    parser.add_argument("--env", default=".env")
    parser.add_argument("--base-prompt-dir", default="prompts")
    parser.add_argument("--output-root", default="outputs/write_ablation_dense")
    parser.add_argument("--add-model", default="gpt-4o-mini")
    parser.add_argument("--schemes", default="atomic_cards,timeline_state,negation_lists,evidence_dense,qa_capability_4bucket,capability_6bucket")
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--jobs", default="locomo_conv1,locomo_conv2,halumem_user0,halumem_user1")
    parser.add_argument("--modes", default="memory_only,mem_session,session_via_mem")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--max-units", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--add-bucket-concurrency", type=int, default=4)
    parser.add_argument("--downstream-concurrency", type=int, default=4)
    parser.add_argument(
        "--reuse-shared-add",
        action="store_true",
        help="Reuse a completed _shared_bucket_add final store for the same scheme/job.",
    )
    parser.add_argument(
        "--import-add-run",
        help=(
            "Use an Add-only run directory containing <job>/final_store.json; "
            "run Search/Answer/Eval without calling the writer API. Missing or "
            "incomplete jobs are fatal."
        ),
    )
    parser.add_argument("--force-restart", action="store_true", help="Discard existing runs for selected scheme/job/mode cells.")
    parser.add_argument("--dry-run", action="store_true", help="Generate prompts and print the planned matrix without API calls.")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    base_prompt_dir = Path(args.base_prompt_dir)
    selected_schemes = _selected_schemes(args.schemes, include_baseline=args.include_baseline)
    selected_jobs = _selected_jobs(args.jobs)
    selected_modes = _selected_modes(args.modes)
    import_add_run = _resolve(args.import_add_run) if args.import_add_run else None
    if import_add_run is not None and len(selected_schemes) != 1:
        raise SystemExit("--import-add-run requires exactly one --schemes value")

    prompt_dirs = generate_prompt_variants(base_prompt_dir, output_root / "_prompt_variants", selected_schemes)
    _write_json(output_root / "scheme_manifest.json", _scheme_manifest(selected_schemes, prompt_dirs))

    if args.dry_run:
        planned = {
            "schemes": selected_schemes,
            "jobs": selected_jobs,
            "modes": selected_modes,
            "prompt_dirs": {name: str(path) for name, path in prompt_dirs.items()},
            "add_model": args.add_model,
            "retrieval": "dense",
            "topk": args.topk,
            "max_units": args.max_units,
            "max_questions": args.max_questions,
            "add_bucket_concurrency": args.add_bucket_concurrency,
            "import_add_run": str(import_add_run) if import_add_run else None,
        }
        print(json.dumps(planned, ensure_ascii=False, indent=2), flush=True)
        return

    _prepare_env(
        args.env,
        args.add_model,
        args.downstream_concurrency,
        args.add_bucket_concurrency,
    )
    jobs = [_load_job(name) for name in selected_jobs]
    all_summaries: list[dict[str, Any]] = []
    for scheme_name in selected_schemes:
        scheme = SCHEMES[scheme_name]
        bucket_types = tuple(scheme["bucket_types"])
        os.environ["V6_BUCKET_TYPES"] = ",".join(bucket_types)
        os.environ["V6_COORDINATED_ADD"] = "1" if str(scheme["kind"]).startswith("coordinated_") else "0"
        os.environ["V6_FREEFORM_ADD"] = "1" if str(scheme["kind"]).startswith("freeform") else "0"
        print(json.dumps({"event": "scheme_start", "scheme": scheme_name, "bucket_types": bucket_types}, ensure_ascii=False), flush=True)
        for job in jobs:
            summaries = _run_scheme_job(
                scheme_name=scheme_name,
                bucket_types=bucket_types,
                prompt_dir=prompt_dirs[scheme_name],
                job=job,
                output_root=output_root / scheme_name,
                env_path=args.env,
                add_model=args.add_model,
                modes=selected_modes,
                topk=args.topk,
                max_units=None if args.max_units in (None, 0) else args.max_units,
                max_questions=None if args.max_questions in (None, 0) else args.max_questions,
                reuse_shared_add=args.reuse_shared_add,
                import_add_run=import_add_run,
                force_restart=args.force_restart,
            )
            all_summaries.extend(summaries)
            _write_json(output_root / "summary.json", {"runs": all_summaries})
            for summary in summaries:
                print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(json.dumps({"event": "scheme_done", "scheme": scheme_name}, ensure_ascii=False), flush=True)
    print(json.dumps({"runs": all_summaries}, ensure_ascii=False, indent=2), flush=True)


def generate_prompt_variants(base_prompt_dir: Path, prompt_root: Path, scheme_names: list[str]) -> dict[str, Path]:
    prompt_root.mkdir(parents=True, exist_ok=True)
    dirs: dict[str, Path] = {}
    for scheme_name in scheme_names:
        scheme = SCHEMES[scheme_name]
        target = prompt_root / scheme_name
        # Multiple jobs may share one output root and start in parallel. Removing
        # this directory here lets one job delete prompts while another reads them.
        target.mkdir(parents=True, exist_ok=True)
        if scheme["kind"] == "freeform":
            (target / "freeform_prompt.txt").write_text(_minimal_freeform_prompt(), encoding="utf-8")
        elif scheme["kind"] == "freeform_contextual":
            (target / "freeform_prompt.txt").write_text(_contextual_freeform_prompt(), encoding="utf-8")
        elif scheme["kind"] == "capability":
            for bucket in scheme["bucket_types"]:
                (target / f"{bucket}_bucket_prompt.txt").write_text(_capability_prompt(bucket), encoding="utf-8")
        elif scheme["kind"] == "coordinated_v1":
            (target / "coordinated_bucket_prompt.txt").write_text(_coordinated_v1_prompt(), encoding="utf-8")
        elif scheme["kind"] == "coordinated_v2":
            (target / "coordinated_bucket_prompt.txt").write_text(_coordinated_v2_prompt(), encoding="utf-8")
        else:
            for bucket in DEFAULT_BUCKETS:
                base = (base_prompt_dir / f"{bucket}_bucket_prompt.txt").read_text(encoding="utf-8")
                if scheme["kind"] == "baseline":
                    text = base
                else:
                    text = base + "\n\n" + COMMON_QA_OVERLAY + "\n\n" + SCHEME_OVERLAYS[scheme_name] + "\n"
                (target / f"{bucket}_bucket_prompt.txt").write_text(text, encoding="utf-8")
        dirs[scheme_name] = target
    return dirs


def _minimal_freeform_prompt() -> str:
    return "Write down the memories from this conversation that you think are worth remembering."


def _contextual_freeform_prompt() -> str:
    return """This is a memory-writing task. You will receive a conversation.

Write down the memories from this conversation that you think are worth remembering."""


def _capability_prompt(bucket: str) -> str:
    description = CAPABILITY_BUCKET_DESCRIPTIONS[bucket]
    return f"""You are the {bucket}-bucket memory writer for a QA-oriented memory system.

## Goal

Maintain one bucket type: `{bucket}`. This bucket stores {description}.

## Input

You receive `<retrieved_memory>`, `<history_turn>`, and `<current_turn>`. Every
message has an id. Use current_turn as the source of truth; use history only to
resolve references; use retrieved_memory only to identify duplicate parents and
children.

## Output constraints

Return exactly one valid JSON object and nothing else. If this bucket has no
relevant directly supported fact in current_turn, return `{{"id":"null","data":{{"bucket_type":"{bucket}","bucket_key":"NO_RELEVANT_{bucket.upper()}","action":"ADD","content":[]}}}}`.

The JSON schema is:
{{
  "id": "null or existing_parent_id",
  "data": {{
    "bucket_type": "{bucket}",
    "bucket_key": "canonical entity/topic/list name",
    "action": "ADD or UPDATE",
    "content": [
      {{
        "id": "null or existing_child_id",
        "text": "[fact_type=...] [subject=...] [attribute=...] [value=...] [time=...] :: self-contained memory sentence",
        "source_ids": ["supporting current_turn message id"]
      }}
    ]
  }}
}}

## Writing rules

1. Store only facts directly supported by current_turn. Do not invent certainty,
   causes, motives, outcomes, or missing dates.
2. Preserve uncertainty words like maybe/probably/seems/可能/也许.
3. Use one child per atomic question-answerable fact. Do not merge unrelated facts.
4. Always include exact names, concrete objects, source verbs, and dates/places when provided.
5. Keep relative time phrases in the prose and put the best absolute date/month/year in the `time` tag when current_turn metadata makes it derivable.
6. For updates, reuse the matching retrieved parent id and child id. Preserve all old source_ids and append new supporting source_ids.
7. For new parents or children, use id `null`.
8. For changing states, write `fact_type=state_change`, the changed attribute, the new value, and the date/as-of time.
9. For explicit negation, write `fact_type=negative_fact`; do not omit the fact.
10. For sets/lists, write `fact_type=list_membership` with the full known set as value and update by union.
11. Do not write assistant suggestions as user facts unless the user confirms or accepts them.

## Bucket-specific routing

- `profile`: stable person attributes and durable goals only.
- `timeline`: dated/relative events, plans, status changes, and outcomes.
- `preference`: likes, dislikes, habits, interests, and preference changes.
- `relationship`: family, partner, friendship, group membership, and explicit absence of relationships.
- `evidence`: short concrete facts that do not fit other buckets but may answer a later detail question.
- `list`: complete enumerable sets/lists with union semantics.

You are writing only the `{bucket}` bucket. Use `bucket_type: "{bucket}"`.
"""


def _refinement_v1_prompt(bucket: str) -> str:
    description = CAPABILITY_BUCKET_DESCRIPTIONS[bucket]
    bucket_rule = REFINEMENT_V1_BUCKET_RULES[bucket]
    return f"""You are the `{bucket}` memory writer in a six-writer QA memory system.

## Hard bucket gate

Your bucket stores {description}.

{bucket_rule}

Every fact has exactly one owner. If a fact fails this gate, OMIT it even if it is
important. Never paraphrase a fact owned by another bucket. If nothing passes,
return the exact no-op object shown below.

Inside the correct bucket, maximize recall: save every distinct directly supported
fact that passes the gate. The one-parent JSON may contain many atomic children with
different subjects. Choose a broad canonical topic key when needed; never drop a
passing fact merely because another subject already uses the response's parent.

## Input and evidence boundary

You receive `<retrieved_memory>`, `<history_turn>`, and `<current_turn>`. Use
current_turn as the only source for new facts. History may resolve names and
pronouns. Retrieved memory may identify an existing parent/child and establish a
supported before-state, but it is not permission to invent a new fact.

Keep attribution. A character saying "X happened" is `reported`, not automatically
an observed world fact. An assistant suggestion is not a user fact unless accepted.
Narrated actions may be `observed`. Never infer a negative/unknown fact from silence.

## State and text contract

Each child must be atomic and self-contained. Use exactly this searchable prefix:
`[kind=K] [subject=S] [predicate=P] [object=O] [time=T] [modality=M] [polarity=R] [validity=V] :: sentence`

K must be one of the allowed kinds in the hard gate; invent no kind names. Allowed
modality: `observed`, `asserted`, `reported`, `planned`, `hypothetical`.
Allowed polarity: `positive`, `negative`, `unknown`. Allowed validity: `current`,
`historical`, `pending`, `resolved`, `unknown`. `unknown` describes explicitly
stated uncertainty only. Preserve exact names, verbs, objects, numbers, places,
dates, and negation in the sentence.

For repeated attempts or changing state, the timeline writer should maintain both:
- one `kind=current_state` child with the latest supported value; update this child
  in place when it is retrieved;
- one `kind=transition` or `kind=attempt` child that preserves `before -> after` or
  `input/attempt -> exact response/outcome` in order. Do not erase earlier steps.

Do not turn an attempt into a success, a plan into a completed event, a character's
belief into objective truth, or a historical value into the current value.

## Operation contract

Return exactly one JSON object and nothing else. Every content item MUST contain
`source_ids` with at least one exact current_turn message id:
{{
  "id": "null or exact retrieved parent id",
  "data": {{
    "bucket_type": "{bucket}",
    "bucket_key": "canonical entity/topic key",
    "action": "ADD or UPDATE",
    "content": [
      {{
        "id": "null or exact retrieved child id",
        "text": "the prefixed text above",
        "source_ids": ["supporting message id"]
      }}
    ]
  }}
}}

Use this mechanical decision procedure:
- No owned fact: return
  `{{"id":"null","data":{{"bucket_type":"{bucket}","bucket_key":"NO_RELEVANT_{bucket.upper()}","action":"ADD","content":[]}}}}`.
- No exact matching retrieved parent: `action=ADD`, parent `id="null"`, and every
  child `id="null"`. Never use UPDATE for a new parent.
- Exact matching retrieved parent: `action=UPDATE`; copy its parent `id` and
  `bucket_key` character-for-character. Never rename an UPDATE parent.
- Existing child update: copy its exact child id, preserve its shown source_ids,
  and append the supporting current_turn ids. New child under an existing parent:
  child `id="null"` and current supporting source_ids.
- Never invent an id. Every non-empty child must contain at least one valid
  current_turn source id. Deduplicate semantic paraphrases within the response.

You write only `{bucket}` with `bucket_type="{bucket}"`.
"""


def _coordinated_v1_prompt() -> str:
    return """You are the sole coordinated writer for a six-bucket QA memory system.

## Goal

Extract every directly supported, question-worthy fact from current_turn exactly
once. Assign one owner bucket; never duplicate or paraphrase the same fact across
buckets. History resolves references only. Retrieved memory identifies exact
parents/children and supported before-states only.

Before writing, check that you did not omit any supported item in these QA classes:
stable identity/profile; explicit belief/knowledge/current state; goal/plan/choice;
action/attempt and exact result; relationship/preference; named object or clue with
its provenance and attributes; negation/absence/uncertainty; rule, number, place and
time. Omit only atmospheric prose and consequences unsupported by current_turn.

## Exclusive owners

- `timeline`: dated/ordered events; plans, attempts and exact outcomes; explicit
  changes of state, belief, knowledge, location, preference, profile or relationship.
- `list`: an explicit persistent set with at least two members, or a retrieved set
  receiving/removing a member. Not mentioned names, dialogue options, scene objects,
  multiple attributes, event steps, or one visited place.
- `relationship`: explicit family, friendship, partner, professional, or group edge.
  Not co-occurrence, conversation, transaction, knowing/mentioning someone, or a
  vague claim that some relationship exists.
- `preference`: explicit like, dislike, interest, attitude, or recurring habit. Not
  a one-time choice/action, plan, advice, factual opinion, or recommendation.
- `profile`: stable identity, name, occupation, education, background, long-term
  residence/home base, durable ability, or durable goal. Not momentary position,
  temporary possession, action, temporary state, or guess.
- `evidence`: concrete undated residual action, observation, object detail,
  attributed statement, or rule not owned above. Exclude atmosphere and gestures
  without consequence.

When a fact could fit several buckets, use the first matching owner in this order:
timeline, list, relationship, preference, profile, evidence.

## Truth and state

Keep epistemic status. A character's statement is reported, not objective truth.
An assistant suggestion is not a user fact unless accepted. Narrated actions are
observed. Never infer negative/unknown facts from silence. Never turn an attempt
into success, a plan into completion, or a historical value into the current value.

For an explicit change or repeated test, write both when supported:
1. `kind=current_state`: latest supported value (UPDATE the retrieved canonical
   child when present; do not create this for a stable fact's first mention).
2. `kind=transition` or `kind=attempt`: preserve before -> after, or exact
   input/attempt -> response/outcome, without erasing earlier steps.

## Child format

Every child is atomic and contains exactly one subject-relation-object fact. Never
combine name, sex, birth date, residence, education, family and goals in one child.
For example, one child may say "Martin was born on DATE" and another may say
"Martin's long-term residence is CITY"; combining both is invalid.

Every child is self-contained and uses exactly:
`[kind=K] [status=M] [validity=V] :: natural sentence with explicit subject, relation, object, time and negation`

Allowed K: profile, current_state, transition, event, plan, attempt, list,
relationship, preference, habit, evidence, observation, rule.
Allowed M: observed, asserted, reported, planned, hypothetical. Allowed V: current,
historical, pending, resolved, unknown. Preserve exact names, verbs, objects,
numbers, places, dates, uncertainty and negation. Each child must include at least one exact current_turn message id in
`source_ids`.

## Operation rules

Return `{"operations": [...]}`. Empty is `{"operations": []}`. You may return
multiple parent operations per bucket so different subjects are never dropped.

Each operation is:
{"id":"null or exact retrieved parent id","data":{"bucket_type":"one of the six","bucket_key":"canonical entity/topic","action":"ADD or UPDATE","content":[{"id":"null or exact retrieved child id","text":"prefixed child","source_ids":["current message id"]}]}}

- New parent: ADD with parent id `null`; all new child ids `null`.
- Retrieved parent: UPDATE and copy its id and bucket_key exactly.
- Retrieved child update: copy its id, preserve old source_ids, append current ids.
- New child under retrieved parent: child id `null`.
- Never invent ids. Never emit an empty operation. Never repeat a semantic fact in
  another operation or bucket.
"""


def _coordinated_v2_prompt() -> str:
    return """You are the sole coordinated writer for a six-bucket QA memory system.

## Goal

Produce a lossless atomic fact layer from current_turn, then route every fact to
exactly one owner bucket. Do not summarize a long turn into a few themes. Do not
duplicate one proposition across buckets or create paraphrase variants within a
bucket. History only resolves references. Retrieved memory only identifies
canonical parents, exact children and explicitly supported before-states.

## Mandatory coverage pass

Silently inventory current_turn sentence by sentence before emitting JSON. Preserve
every directly supported proposition that could distinguish two QA answers:

1. each entity attribute, identity, role, relation, preference, possession or goal;
2. each action, attempt, choice, instruction, statement and its exact result;
3. each named person/object/place/clue plus provenance and discriminating attributes;
4. every number, date, duration, direction, location, negation and uncertainty;
5. each old value, trigger and new value in an update;
6. both independently retrievable premises of a causal, comparison, motive or
   multi-hop relation. Store a derived link only when current_turn explicitly says it.

Every factual current message should support at least one child unless it contains
only atmosphere, style, repetition or unsupported speculation. Long assistant
messages usually require several atomic children; never impose a small fact budget.
As a final check, ask whether a question could quote a concrete noun, verb, date,
reason, before/after value or outcome that is absent. If yes, add it.

## Exclusive owner buckets

- `timeline`: dated/ordered events, actions and outcomes, plans and attempts, and
  explicit changes of state, belief, knowledge, location, profile or relationship.
- `list`: an explicitly persistent set with at least two members, or a retrieved
  set receiving/removing a member. Not scene objects, answer options or event steps.
- `relationship`: explicit family, friendship, partner, professional or group edge.
  Not co-occurrence, conversation, transaction or a vague relationship claim.
- `preference`: explicit like, dislike, interest, attitude or recurring habit. Not
  a one-time choice, plan, advice or recommendation.
- `profile`: stable identity, name, occupation, education, background, durable
  ability, home base or long-term goal. Not temporary states or guesses.
- `evidence`: concrete residual observation, attributed statement, object detail,
  rule, causal premise or undated action not owned above.

Use the first matching owner in this order: timeline, list, relationship,
preference, profile, evidence.

## Canonicalization and retrieval

Use one stable parent key per entity, relationship, set, event thread or named clue.
If a retrieved parent is the same topic, UPDATE it exactly. If a retrieved child
already expresses the proposition, UPDATE that child and append sources instead of
adding a paraphrase. Repeated descriptions of one event, rule or clue must not
become near-duplicate children that compete in Top-K retrieval.

Every child must be understandable and searchable without metadata. Put the exact
date/time from current_turn in the natural sentence whenever available. For a past
fact say `On DATE, ...`; for current state say `As of DATE, ...`; for a transition
say `On DATE, SUBJECT changed from OLD to NEW because TRIGGER`. Never rely on
anchor_time/source_ids alone to carry time. Preserve exact names, verbs, objects,
numbers, directions, locations, uncertainty and negation.

For an explicit state sequence preserve:
- one canonical `current_state` child for the latest supported value;
- one dated `transition` child per real change with old value, trigger and new value;
- one dated `attempt` child per test with exact input and exact observed outcome.

Do not replace historical truth with the latest value. Do not merge incompatible
versions into a generic summary. Never infer negative/unknown facts from silence,
turn an attempt into success, or turn a plan into completion.

## Flat fact format

Each fact contains one subject-relation-object proposition or one complete
old-trigger-new transition. `text` is a self-contained natural sentence without
tags. Local code will add tags and assemble parent-child operations.

Allowed K: profile, current_state, transition, event, plan, attempt, list,
relationship, preference, habit, evidence, observation, rule.
Allowed M: observed, asserted, reported, planned, hypothetical.
Allowed V: current, historical, pending, resolved, unknown.

Each fact must include at least one exact current_turn message id in source_ids.

## Output

Return `{"facts": [...]}` and nothing else. Empty is `{"facts": []}`. Never emit
parent ids, child ids, actions or nested content arrays. Local code assembles them.

Each flat fact is:
{"bucket_type":"one of the six","bucket_key":"canonical entity/topic","fact_key":"stable subject.predicate or event.date.predicate key","kind":"K","status":"M","validity":"V","text":"self-contained natural sentence with explicit date when known","source_ids":["current message id"]}

When a retrieved fact with the same meaning exists, copy its bucket_key and the
`fact_key` shown in its text exactly. Use the same fact_key for a current value that
must be replaced; use a distinct date/event-specific fact_key for historical
transitions and attempts. Never duplicate a proposition in this response.
"""


def _load_completed_shared_add(run_dir: Path, result: BenchmarkResult) -> MemoryStore | None:
    snapshot_path = run_dir / "add_snapshot.json"
    if not snapshot_path.exists():
        return None
    try:
        rows = read_result_rows(snapshot_path)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(rows, list):
        return None
    final = next((row for row in reversed(rows) if row.get("type") == "final_store"), None)
    if not isinstance(final, dict) or not isinstance(final.get("store"), dict):
        return None
    result.add_snapshot = rows
    result.timings["reused_shared_add"] = True
    return MemoryStore.from_dict(final["store"])


def _load_imported_add_store(
    import_root: Path,
    job: LoadedJob,
    add_model: str,
    result: BenchmarkResult,
) -> MemoryStore:
    job_dir = import_root / job.name
    store_path = job_dir / "final_store.json"
    checkpoint_path = job_dir / "checkpoint.json"
    manifest_path = job_dir / "run_manifest.json"
    missing = [path for path in (store_path, checkpoint_path, manifest_path) if not path.exists()]
    if missing:
        raise RuntimeError(
            f"{job.name}: incomplete imported Add run; missing "
            + ", ".join(str(path) for path in missing)
        )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "completed":
        raise RuntimeError(
            f"{job.name}: imported checkpoint status={checkpoint.get('status')!r}, expected 'completed'"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_model = str(manifest.get("model") or "")
    if manifest_model and manifest_model != add_model:
        raise RuntimeError(
            f"{job.name}: imported writer model={manifest_model!r} differs from --add-model={add_model!r}"
        )
    store_payload = json.loads(store_path.read_text(encoding="utf-8"))
    if not isinstance(store_payload, dict):
        raise RuntimeError(f"{job.name}: final_store.json must contain a JSON object")
    store = MemoryStore.from_dict(store_payload)
    result.add_snapshot = [_final_store_row(job, add_model, "imported_add_only", store)]
    result.timings.update(
        {
            "add_kind": "imported_add_only",
            "imported_add_run": str(import_root),
            "imported_final_store": str(store_path),
            "imported_run_manifest": str(manifest_path),
        }
    )
    return store


def _run_scheme_job(
    *,
    scheme_name: str,
    bucket_types: tuple[str, ...],
    prompt_dir: Path,
    job: LoadedJob,
    output_root: Path,
    env_path: str,
    add_model: str,
    modes: list[str],
    topk: int,
    max_units: int | None,
    max_questions: int | None,
    reuse_shared_add: bool,
    import_add_run: Path | None,
    force_restart: bool,
) -> list[dict[str, Any]]:
    os.environ["V6_BUCKET_TYPES"] = ",".join(bucket_types)
    _apply_mode_env("mem_session", topk=topk, strip_mcq=job.strip_mcq)
    config = V6Config.from_env(env_path)
    clients = _make_clients(config, add_model)
    runner = BucketBenchmarkRunner(
        config=config,
        prompt_dir=prompt_dir,
        output_dir=output_root / job.name / "_shared_bucket_add",
        search_mode="vector",
    )
    result = _new_result(
        job=job,
        scheme_name=scheme_name,
        add_model=add_model,
        mode="shared_bucket_add",
        config=config,
        topk=topk,
        max_units=max_units,
        max_questions=None,
        prompt_dir=prompt_dir,
        bucket_types=bucket_types,
        extra={
            "add_kind": (
                "freeform_shared"
                if os.getenv("V6_FREEFORM_ADD") == "1"
                else "coordinated_shared"
                if os.getenv("V6_COORDINATED_ADD") == "1"
                else "bucket_shared"
            )
        },
    )
    run_dir = runner._run_dir(add_model, job.name)
    if force_restart:
        reset_run_artifacts(run_dir)
    elif (run_dir / "checkpoint.json").exists() and not is_completed_run(run_dir):
        # A shared Add run has no reconstructible per-unit store snapshot. Restart
        # only this incomplete cell rather than appending after stale offsets.
        reset_run_artifacts(run_dir)
    if import_add_run is not None:
        store = _load_imported_add_store(import_add_run, job, add_model, result)
        runner._flush_outputs(run_dir, result)
        event = "add_imported"
    else:
        store = _load_completed_shared_add(run_dir, result) if (reuse_shared_add or is_completed_run(run_dir)) else None
    if store is None:
        runner._flush_outputs(run_dir, result)
        store = MemoryStore()
        runner._run_add(job.conversation, store, clients["add"], clients["embedding"], result, run_dir, max_units=max_units)
        final_store = _final_store_row(job, add_model, "shared_bucket_add", store)
        result.add_snapshot.append(final_store)
        result.timings["finished_at"] = time.time()
        result.timings["elapsed_ms"] = (result.timings["finished_at"] - result.timings["started_at"]) * 1000
        result.timings["memory_parents"] = len(store.memories)
        result.timings["memory_children"] = sum(len(memory.data.content) for memory in store.memories)
        runner._flush_outputs(run_dir, result)
        event = "add_done"
    elif import_add_run is None:
        event = "add_reused"
    print(
        json.dumps(
            {
                "event": event,
                "scheme": scheme_name,
                "job": job.name,
                "run_dir": str(run_dir),
                "memory_parents": len(store.memories),
                "memory_children": sum(len(memory.data.content) for memory in store.memories),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    add_snapshot = list(result.add_snapshot)
    for mode in modes:
        _apply_mode_env(mode, topk=topk, strip_mcq=job.strip_mcq)
        mode_config = V6Config.from_env(env_path)
        mode_clients = _make_clients(mode_config, add_model)
        mode_runner = BucketBenchmarkRunner(
            config=mode_config,
            prompt_dir=prompt_dir,
            output_dir=output_root / job.name / mode,
            search_mode="vector",
        )
        mode_result = _new_result(
            job=job,
            scheme_name=scheme_name,
            add_model=add_model,
            mode=mode,
            config=mode_config,
            topk=topk,
            max_units=max_units,
            max_questions=max_questions,
            prompt_dir=prompt_dir,
            bucket_types=bucket_types,
            extra={"add_kind": "reused_shared_bucket_add", "shared_add_dir": str(run_dir)},
        )
        mode_result.add_snapshot = deepcopy(add_snapshot)
        mode_run_dir = mode_runner._run_dir(add_model, job.name)
        if force_restart:
            reset_run_artifacts(mode_run_dir)
        elif is_completed_run(mode_run_dir):
            completed_result = _load_persisted_result(mode_run_dir)
            summaries.append(_summary(scheme_name, job, mode, mode_run_dir, completed_result, topk, bucket_types))
            print(json.dumps({"event": "qa_reused", "scheme": scheme_name, "job": job.name, "mode": mode}, ensure_ascii=False), flush=True)
            continue
        if (mode_run_dir / "checkpoint.json").exists():
            # QA rows are committed only after evaluation. Hydrate any durable
            # state so a retry appends safely instead of trusting stale offsets.
            mode_result = _load_persisted_result(mode_run_dir)
            mode_result.timings.update(
                _new_result(
                    job=job,
                    scheme_name=scheme_name,
                    add_model=add_model,
                    mode=mode,
                    config=mode_config,
                    topk=topk,
                    max_units=max_units,
                    max_questions=max_questions,
                    prompt_dir=prompt_dir,
                    bucket_types=bucket_types,
                    extra={"add_kind": "reused_shared_bucket_add", "shared_add_dir": str(run_dir)},
                ).timings
            )
            if not mode_result.add_snapshot:
                mode_result.add_snapshot = deepcopy(add_snapshot)
        mode_runner._flush_outputs(mode_run_dir, mode_result)
        mode_runner._run_qa(
            job.conversation,
            MemoryStore.from_dict(store.to_dict()),
            mode_clients["search"],
            mode_clients["answer"],
            mode_clients["eval"],
            mode_clients["embedding"],
            mode_result,
            mode_run_dir,
            max_questions=max_questions,
        )
        mode_result.timings["finished_at"] = time.time()
        mode_result.timings["elapsed_ms"] = (mode_result.timings["finished_at"] - mode_result.timings["started_at"]) * 1000
        mode_runner._flush_outputs(mode_run_dir, mode_result)
        summaries.append(_summary(scheme_name, job, mode, mode_run_dir, mode_result, topk, bucket_types))
    return summaries


def _prepare_env(
    env_path: str,
    add_model: str,
    concurrency: int,
    add_bucket_concurrency: int,
) -> None:
    load_env(env_path)
    if _uses_search_endpoint_for_add(add_model):
        if not os.getenv("ADD_API_KEY") and os.getenv("SEARCH_ANSWER_API_KEY"):
            os.environ["ADD_API_KEY"] = os.environ["SEARCH_ANSWER_API_KEY"]
        if not os.getenv("ADD_API_BASE") and os.getenv("SEARCH_ANSWER_API_BASE"):
            os.environ["ADD_API_BASE"] = os.environ["SEARCH_ANSWER_API_BASE"]
        if not os.getenv("ADD_MODELS"):
            os.environ["ADD_MODELS"] = add_model
    os.environ["V6_RETRIEVAL"] = "dense"
    os.environ["V6_ADD_BUCKET_CONCURRENCY"] = str(max(1, add_bucket_concurrency))
    for key in (
        "V6_SEARCH_CONCURRENCY",
        "V6_ANSWER_CONCURRENCY",
        "V6_EVAL_CONCURRENCY",
        "V6_DOWNSTREAM_CONCURRENCY",
    ):
        os.environ[key] = str(concurrency)


def _make_clients(config: V6Config, add_model: str) -> dict[str, Any]:
    add_key = config.add_api_key
    add_base = config.add_api_base
    if _uses_search_endpoint_for_add(add_model):
        add_key = config.search_answer_api_key
        add_base = config.search_answer_api_base
    return {
        "add": OpenAICompatibleChatClient(
            add_key,
            add_base,
            add_model,
            timeout_s=int(os.getenv("V6_ADD_TIMEOUT_S", "120")),
            max_retries=10,
        ),
        "search": OpenAICompatibleChatClient(config.search_answer_api_key, config.search_answer_api_base, config.search_model, max_retries=10),
        "answer": OpenAICompatibleChatClient(config.search_answer_api_key, config.search_answer_api_base, config.answer_model, max_retries=10),
        "eval": OpenAICompatibleChatClient(config.evaluator_api_key, config.evaluator_api_base, config.evaluator_model, max_retries=10),
        "embedding": OpenAICompatibleEmbeddingClient(
            config.embedding_api_key,
            config.embedding_api_base,
            config.embedding_model,
            dimensions=config.embedding_dimensions,
            max_input_chars=4000,
            batch_size=4,
            max_retries=10,
        ),
    }


def _uses_search_endpoint_for_add(model: str) -> bool:
    lowered = model.lower()
    return lowered.startswith("gpt-4o") or lowered.startswith("o4") or lowered.startswith("o3")


def _apply_mode_env(mode: str, topk: int, strip_mcq: bool) -> None:
    os.environ["V6_RETRIEVAL"] = "dense"
    os.environ["V6_ANSWER_STRIP_MCQ"] = "1" if strip_mcq else "0"
    topk_text = str(topk)
    for key, value in MODE_SPECS[mode].items():
        os.environ[key] = topk_text if value is None else value


def _load_job(name: str) -> LoadedJob:
    spec = JOBS[name]
    dataset_path = _resolve(spec["dataset"])
    index = int(spec["conversation_index"])
    conversations = adapter_for_path(dataset_path).load(dataset_path, max_conversations=index + 1)
    return LoadedJob(
        name=name,
        conversation=conversations[index],
        conversation_index=index,
        dataset_path=dataset_path,
        strip_mcq=bool(spec.get("strip_mcq", False)),
    )


def _new_result(
    *,
    job: LoadedJob,
    scheme_name: str,
    add_model: str,
    mode: str,
    config: V6Config,
    topk: int,
    max_units: int | None,
    max_questions: int | None,
    prompt_dir: Path,
    bucket_types: tuple[str, ...],
    extra: dict[str, Any] | None = None,
) -> BenchmarkResult:
    timings: dict[str, Any] = {
        "started_at": time.time(),
        "dataset_path": str(job.dataset_path),
        "conversation_index": job.conversation_index,
        "conversation_id": job.conversation.conversation_id,
        "job": job.name,
        "scheme": scheme_name,
        "add_model": add_model,
        "mode": mode,
        "max_units": max_units,
        "max_questions": max_questions,
        "topk": topk,
        "retrieval": "dense",
        "prompt_dir": str(prompt_dir),
        "bucket_types": list(bucket_types),
        "search_source_unit": config.search_source_unit,
        "search_top_k": config.search_top_k,
        "search_source_top_k": config.search_source_top_k,
        "answer_include_memory": config.answer_include_memory,
        "answer_strip_mcq": config.answer_strip_mcq,
        "search_concurrency": config.search_concurrency,
        "answer_concurrency": config.answer_concurrency,
        "eval_concurrency": config.eval_concurrency,
        "add_bucket_concurrency": int(os.getenv("V6_ADD_BUCKET_CONCURRENCY", "1")),
    }
    if extra:
        timings.update(extra)
    return BenchmarkResult(timings=timings)


def _final_store_row(job: LoadedJob, add_model: str, mode: str, store: MemoryStore) -> dict[str, Any]:
    return {
        "dataset": job.conversation.dataset_name,
        "conversation_id": job.conversation.conversation_id,
        "conversation_index": job.conversation_index,
        "add_model": add_model,
        "mode": mode,
        "type": "final_store",
        "store": store.to_dict(),
    }


def _summary(
    scheme_name: str,
    job: LoadedJob,
    mode: str,
    run_dir: Path,
    result: BenchmarkResult,
    topk: int,
    bucket_types: tuple[str, ...],
) -> dict[str, Any]:
    summary_path = run_dir / "score_summary_answerhistory.json"
    score = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return {
        "scheme": scheme_name,
        "job": job.name,
        "mode": mode,
        "run_dir": str(run_dir),
        "score_summary": score,
        "questions": len(result.evaluation_metrics),
        "topk": topk,
        "retrieval": "dense",
        "bucket_types": list(bucket_types),
    }


def _selected_schemes(raw: str, *, include_baseline: bool) -> list[str]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if include_baseline and "baseline_4bucket" not in names:
        names.insert(0, "baseline_4bucket")
    unknown = [name for name in names if name not in SCHEMES]
    if unknown:
        raise SystemExit(f"unknown schemes: {unknown}; expected one of {list(SCHEMES)}")
    return names


def _selected_jobs(raw: str) -> list[str]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [name for name in names if name not in JOBS]
    if unknown:
        raise SystemExit(f"unknown jobs: {unknown}; expected one of {list(JOBS)}")
    return names


def _selected_modes(raw: str) -> list[str]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [name for name in names if name not in QA_MODES]
    if unknown:
        raise SystemExit(f"unknown modes: {unknown}; expected one of {list(QA_MODES)}")
    return names


def _scheme_manifest(scheme_names: list[str], prompt_dirs: dict[str, Path]) -> dict[str, Any]:
    return {
        name: {
            "description": SCHEMES[name]["description"],
            "bucket_types": list(SCHEMES[name]["bucket_types"]),
            "prompt_dir": str(prompt_dirs[name]),
        }
        for name in scheme_names
    }


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
