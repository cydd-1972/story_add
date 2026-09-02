# Memory Writing Experiment Catalog

This directory is the stable index for historical memory-writing experiments. It links to original local outputs instead of copying large artifacts.

## Files

- `index.html`: filterable experiment browser.
- `catalog.json` / `catalog.csv`: normalized curated rows.
- `all_score_files.json` / `all_score_files.csv`: every score summary under `outputs/`.
- `family_manifest.json`: root map, including missing historical roots.

## Field semantics

- `writer_history_embedding` retrieves previous memory for the writer.
- `downstream_embedding` retrieves memory/evidence for downstream QA. These are separate stages.
- `confirmed` comes from a persisted summary/timing/manifest; `inferred` is reconstructed from the run family; `reported` has only a screenshot/report aggregate.

## Comparability warnings

1. Historical main matrix: 689 questions. Expanded story trace6 experiments may total 739.
2. Freedom, Qwen3.5-9B, post-processing, and embedding studies are partial-scope.
3. Cached-evidence Opus-answer reruns are not fresh end-to-end retrieval runs.
4. Qwen3-Embedding-8B runs regenerated writer outputs, so embedding and routing effects interact.
5. Story protocols differ (MCQ retained vs natural-language options stripped).
6. Dense/BM25 four-mode roots referenced by old scripts are currently absent and are recorded as missing.

## Counts (2026-08-10T01:39:55)

- Curated rows: 246
- Score files inventoried: 678
- Curated rows with local score path: 242
- Families: 14

| family | rows |
|---|---:|
| Compact canonical Round3 | 8 |
| Early write-shape ablations | 80 |
| Freedom / minimal prompt (claude-opus-4-7) | 6 |
| Freedom / minimal prompt (gpt-4o-mini) | 6 |
| Main writer x answer matrix | 67 |
| Qwen3.5-27B Round2 | 7 |
| Qwen3.5-9B Round2 | 2 |
| Qwen3.5-9B carryover | 2 |
| Reported raw baseline | 4 |
| Round2 post-processing ablation | 24 |
| Write refinement Round0 | 8 |
| Write refinement Round1 | 19 |
| Write refinement Round2 | 8 |
| Writer-history embedding ablation | 5 |
