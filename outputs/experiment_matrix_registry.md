# Writer x Answer Experiment Registry

Updated: 2026-08-03

This file is the authoritative map for the writer/Answer comparison. A result is
usable only when it is marked `valid`. Do not use any `invalid` attempt in score
tables, even if a `score_summary_answerhistory.json` exists.

## Standard Evaluation Set

- `locomo_conv1`, `locomo_conv2`
- `halumem_user0`, `halumem_user1`
- `story_trace1`, `story_trace3`, `story_trace5`, `story_trace6`

All memory rows below use dense `memory_only` retrieval. `raw_session` is a
source-retrieval baseline and has no writer.

## Main Matrix

| Input condition | Writer | 4o-mini Answer | Opus Answer | Status / interpretation |
|---|---|---|---|---|
| `raw_session` | none | `reported_only` | `valid` | Raw is the information-upper-bound baseline, not a writer condition. |
| `minimal_freeform` (Freedom) | `gpt-4o-mini` | `valid_aux_6_jobs` | `valid_aux_cached_search_6_jobs` | Complete auxiliary 2x2 row; not part of the 8-job main matrix. |
| `minimal_freeform` (Freedom) | `claude-opus-4-7` | `valid_aux_6_jobs` | `valid_aux_cached_search_6_jobs` | Complete auxiliary 2x2 row; not a six-bucket or Round-2 result. |
| `capability_6bucket` | `gpt-4o-mini` | `valid` | `valid_cached_search` | Complete 4o-writer row. |
| `capability_6bucket` | `claude-opus-4-7` | `valid_6_of_8_jobs` | `valid_5_of_8_jobs` | Valid but incomplete coverage; do not compare its aggregate directly to 8-job rows. |
| `refine_v2_coverage_chain` (Round 2) | `gpt-4o-mini` | `valid` | `valid_cached_search` | Complete 4o-writer row. |
| `refine_v2_coverage_chain` (Round 2) | `claude-opus-4-7` | `valid` | `valid_snapshot_rerun` | Complete 8-job row; Opus Answer reruns dense search from the same final-store snapshot. |

`valid_cached_search` means dense retrieval was first completed for that same
writer/store, then its saved selected evidence was reused while only Answer and
Eval were rerun. This is intentional: it isolates the Answer-model variable.

`valid_aux_6_jobs` uses the common Freedom coverage only: `halumem_user1`,
`locomo_conv2`, `story_trace1`, `story_trace3`, `story_trace5`, and
`story_trace6`. Do not aggregate it as though it covered all 8 standard jobs.

## Directory Map

### Raw baseline

| Cell | Coverage | Directory / record |
|---|---|---|
| raw + 4o-mini Answer | Historical LoCoMo/HaluMem/novel report values | `outputs/write_refinement_dense/write_refinement_progress.html` only. There is no standalone raw-session result directory with reusable selected evidence. |
| raw + Opus Answer | All 8 standard jobs | `outputs/opus_answer_rerun/raw_session/<job>/gpt-4o-mini/opus_answer/` |

The `gpt-4o-mini` path component in the raw + Opus directory is inherited from
the reused snapshot metadata. It does **not** identify the Answer model; inspect
`llm_trace.jsonl` or `ANSWER_MODEL` metadata, which records `claude-opus-4-7`.

### Original six-bucket (`capability_6bucket`), 4o writer

| Cell | Coverage | Directory |
|---|---|---|
| 4o writer + 4o-mini Answer, LoCoMo/HaluMem | 4 jobs | `outputs/write_ablation_dense/capability_6bucket/<job>/memory_only/gpt-4o-mini/<job>/` |
| 4o writer + 4o-mini Answer, novel | 4 jobs | `outputs/write_refinement_dense/round0_capability_story/capability_6bucket/<job>/memory_only/gpt-4o-mini/<job>/` |
| 4o writer + Opus Answer | All 8 jobs | `outputs/opus_answer_cached_search/4omini_capability_6bucket/<job>/claude-opus-4-7/answer_from_cached_search/` |

### Round 2 (`refine_v2_coverage_chain`), 4o writer

| Cell | Coverage | Directory |
|---|---|---|
| 4o writer + 4o-mini Answer | All 8 jobs | `outputs/write_refinement_dense/round2_flat_coverage_chain/refine_v2_coverage_chain/<job>/memory_only/gpt-4o-mini/<job>/` |
| 4o writer + Opus Answer | All 8 jobs | `outputs/opus_answer_cached_search/4omini_round2/<job>/claude-opus-4-7/answer_from_cached_search/` |

### Current Opus-writer results

| Cell | Coverage | Directory |
|---|---|---|
| Original six-bucket, Opus writer + 4o-mini Answer | 6/8 jobs | `outputs/opus_writer_2x2/final_capability/capability_6bucket/<job>/memory_only/claude-opus-4-7/<job>/` |
| Original six-bucket, Opus writer + Opus Answer | 5/8 jobs | `outputs/opus_answer_cached_search/opus_capability_6bucket/<job>/claude-opus-4-7/answer_from_cached_search/` |
| Round 2, Opus writer + 4o-mini Answer | All 8 jobs | `outputs/opus_writer_2x2/final_round2/refine_v2_coverage_chain/<job>/memory_only/claude-opus-4-7/<job>/` |
| Round 2, Opus writer + Opus Answer | All 8 jobs | `outputs/opus_answer_snapshot_round2/<job>/claude-opus-4-7/<job>/` |

Round-2 Opus Answer runs use the completed shared Add snapshot for the same
writer/store, then regenerate dense search before Opus answering. They are valid
but are not byte-identical evidence-cache reruns.

### Failed Opus-writer attempts -- do not score

The account returned `403 insufficient_user_quota` during these runs. Some
directories contain partial stores or score files whose downstream calls also
failed; none are valid comparison outputs.

| Scheme | Candidate final stores before failure | Partial / failed point | Attempt root |
|---|---|---|---|
| Original six-bucket | `locomo_conv1`, `locomo_conv2`, `halumem_user0` | `halumem_user1` partial; all novel jobs absent | `outputs/opus_writer_2x2/full_capability/capability_6bucket/` |
| Round 2 | `locomo_conv1`, `locomo_conv2`, `halumem_user0`, `halumem_user1` | `story_trace1` partial; later novel jobs absent | `outputs/opus_writer_2x2/full_round2/refine_v2_coverage_chain/` |

After Opus access is restored, audit any candidate store for zero Add errors
before reusing it. Otherwise regenerate the job. Re-run the downstream QA; do
not reuse any score under these two attempt roots.

## Separate Auxiliary Experiment: Minimal Freedom

This is a completed writer x Answer 2x2 for a **different** free-form prompt.
It is useful evidence but must never fill missing six-bucket or Round 2 cells.
It covers only: `halumem_user1`, `locomo_conv2`, and the four novel traces.

| Writer / Answer cell | Directory |
|---|---|
| 4o writer + 4o-mini Answer | `outputs/minimal_freeform_gpt4omini_extended/<group>/minimal_freeform/<job>/memory_only/gpt-4o-mini/<job>/` |
| Opus writer + 4o-mini Answer | `outputs/minimal_freeform_claude_opus_extended/<group>/minimal_freeform/<job>/memory_only/claude-opus-4-7/<job>/` |
| 4o writer + Opus Answer | `outputs/opus_answer_cached_search/4omini_freedom_aux/<job>/claude-opus-4-7/answer_from_cached_search/` |
| Opus writer + Opus Answer | `outputs/opus_answer_cached_search/opus_freedom_aux/<job>/claude-opus-4-7/answer_from_cached_search/` |

Groups: `halumem_user1` and `story_trace5` use `group1`; `story_trace1` and
`story_trace6` use `group2`; `locomo_conv2` and `story_trace3` use `group3`.

## Remaining Work for the Main Matrix

1. Complete the missing original-six-bucket Opus-writer coverage only if that
   scheme remains analytically important: 2 missing 4o-Answer jobs and 3 missing
   Opus-Answer jobs.
2. Add raw + 4o-mini Answer using the same saved raw evidence as raw + Opus
   Answer, if a strict Answer-only raw comparison is required.
3. Replicate the key full-coverage Round-2 cells with multiple seeds before
   making a final model-selection claim.
