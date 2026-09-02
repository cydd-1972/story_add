# Preference optimization data

This directory records writer outputs before preference labeling. It separates
immutable source/candidate data from mutable human or model labels so that a
candidate is never treated as preferred merely because it came from a stronger
model.

## Layout

- `datasets/<dataset_id>/manifest.json`: counts, models, prompts and provenance.
- `datasets/<dataset_id>/conversations/`: original conversation sessions.
- `datasets/<dataset_id>/records/`: aligned neutral writer candidates.
- `datasets/<dataset_id>/final_stores/`: materialized memory stores after local
  parent/child assembly.
- `datasets/<dataset_id>/labels/`: preference judgments, initially empty.
- `schema/`: JSON Schemas for candidate records and future labels.
- `ROUND2_OPUS_WRITER_DATA_README.md`: Round 2 prompt, field ownership and known
  Opus writer issues.
- `ROUND2_POSTPROCESSING_PLAN.md`: field-level examples and executable cleanup
  plan for UUIDs, key normalization, validity, deduplication and source IDs.

## Available candidate archives

| Dataset | Included conversations | Sessions / pairs |
| --- | --- | ---: |
| `novel_round2_516` | 21 novel trajectories | 516 |
| `locomo_round2_conv3_10` | LoCoMo conv3-conv10 | 234 |
| `halumem_round2_user2_19` | HaluMem user2-user19 | 1,245 |

Each pair contains one GPT-4o-mini candidate and one Claude Opus candidate. All
pairs are neutral and unlabeled; model identity alone never determines the
chosen or rejected side.

Rebuild the novel archive with:

```bash
python3 scripts/build_preference_dataset.py --force
```

Rebuild the LoCoMo and HaluMem archives after their add-only runs finish with:

```bash
python3 scripts/build_remaining_round2_preference_pairs.py --force
```

Build the first conservative key-cleaned view with:

```bash
python3 scripts/postprocess_round2_keys.py --force
```

This writes `preference_optimization/postprocessed/round2_key_clean_v1`.
Original `facts` are preserved and each candidate gains `clean_facts` with
one-layer `subject_key`, two-layer `predicate_key`, and raw keys under
`source_fact`.

The builders validate turn alignment, output parsing and API-error fields before
declaring an archive valid. Later turns can contain writer-specific retrieved
memory, so normalize those inputs before turning these neutral candidates into
strict DPO pairs.
