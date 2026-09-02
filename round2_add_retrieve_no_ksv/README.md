# Round2 no-KSV: writer through retrieved memory content

This isolated bundle keeps the Round2 write stage, dense retrieval, and the
cleaned memory content that would be passed to an answer model. It does not
include an answer prompt, answer model, search LLM, or evaluation stage.

For each session, `run_round2.py`:

1. Retrieves existing parent memories with the Round2 dense retriever.
2. Sends the session, recent history, and retrieved memory to the no-KSV
   training prompt in `prompts/no_ksv/prompt.txt`.
3. Converts flat `facts` into local parent/child operations and updates the
   memory store.
4. Writes `retrieved_memory_content.json`, where each session contains the
   cleaned retrieval result: `bucket_type`, `subject_key`, `predicate_key`,
   `text`, and `source_ids` (plus retrieval score).

No answer generation is performed.

The bundled prompt is byte-identical to
`../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/prompt.txt`.
Use `--prompt-file` to select the training-material copy explicitly. The system
prompt is shared across datasets; `run_round2.py` routes `prompt_variant=round2_story`
to an interactive-fiction `dataset_context` and speaker mapping, while LoCoMo and
HaluMem receive their general-chat contexts.

The input loader accepts both the portable test-bundle shape
(`conversation_id` + `units`) and the training archive's interactive-novel shape
(`trajectory_id` + `sessions`). In the latter, `dataset_name=interactive_novel_sft`
selects the novel context automatically.

## Local vLLM environment

The checkpoint shown in the screenshot is a Qwen3.5-9B model in Hugging Face
format. The local writer needs:

- Linux is recommended; vLLM GPU support requires an NVIDIA GPU, a compatible
  CUDA driver, and a CUDA-compatible PyTorch/vLLM build.
- About 20 GB of disk for the checkpoint plus tokenizer/cache space. Runtime
  VRAM depends on dtype and context length; 9B BF16/FP16 inference generally
  needs roughly 20-24 GB for weights and overhead. Use tensor parallelism across
  multiple GPUs when one GPU is insufficient.
- Python 3.10 or newer, `transformers`, `accelerate`, `safetensors`, and vLLM.
  Install `requirements-vllm.txt` only after selecting the PyTorch/CUDA build
  appropriate for the machine.
- The model directory must include `config.json`, `model.safetensors` (or its
  sharded equivalents), `tokenizer.json`, `tokenizer_config.json`, and the
  Qwen chat template. The runner uses that tokenizer's native chat template
  and requests `enable_thinking=False`.
- Dense retrieval still needs an embedding endpoint configured by `EMBEDDING_API_KEY`,
  `EMBEDDING_API_BASE`, and optionally `EMBEDDING_MODEL`. The writer model itself
  does not use `ADD_API_KEY` or `ADD_API_BASE`.
- Create a local `.env` containing `EMBEDDING_API_KEY`,
  `EMBEDDING_API_BASE`, `EMBEDDING_MODEL`, and optionally
  `EMBEDDING_DIMENSIONS`. This file is intentionally not versioned.
- The experiment settings follow the original Round2 runner: temperature `0`,
  `max_tokens=4096`, retrieval threshold `0.6`, Top-5 parents per bucket,
  history window `2`, embedding max input `4000`, embedding batch size `4`,
  timeout `180s`, and request retries `10`. The vLLM-only flags control model
  loading and do not change these data/retrieval settings.

## Run with the local writer

```bash
python3 run_round2.py \
  --input ../round2_add_only/data/conversations/locomo_conv1.json \
  --output outputs/locomo_conv1 \
  --model-path /path/to/opus-round2-qwen3.5-9b-step42 \
  --prompt-file ../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/prompt.txt \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --max-tokens 4096
```

The runner now defaults to `--max-model-len 65536` so long writer inputs are
not limited by a smaller implicit vLLM setting. If this checkpoint's
`config.json` declares a larger context window, you can use `--max-model-len
65536`; vLLM cannot exceed the model's declared maximum. For a multi-GPU host, set `--tensor-parallel-size` to the number of GPUs. If
CUDA graph initialization is problematic, add `--enforce-eager`; this is slower
but often easier to bring up. Use `--max-units 1` for a first smoke run.

Example:

```bash
python3 run_round2.py \
  --input ../round2_add_only/data/conversations/locomo_conv1.json \
  --output outputs/locomo_conv1 \
  --model-path /path/to/trained-no-ksv-model
```

## Export completed rollouts to SFT JSONL

`run_round2.py` creates rollout/store artifacts. The following command is the
separate **rollout-to-SFT postprocessing step**:

```bash
python3 export_sft.py \
  --run-root outputs/native_no_ksv_training_rollouts \
  --output-root outputs/native_no_ksv_rollout_sft_v1 \
  --prompt-file ../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/prompt.txt \
  --validation-jobs <comma-separated-complete-trajectory-ids>
```

The exporter accepts only completed, prompt-hash-matching rollouts. It validates
the exact no-KSV target fields, key shape, visible `source_ids`, per-turn writer
input, store-application errors, and whole-trajectory splits. It emits
`train.jsonl`, `validation.jsonl`, `samples.jsonl`, `prompt.txt`,
`target_schema.json`, `manifest.json`, `README.md`, and `raw_conversations/`.
It does not perform semantic deduplication, entity/coreference merging, or
teacher-text rewriting.

## Evaluate a completed store with the standard QA harness

Place each completed run under `<ADD_ROOT>/<job>/`, then import the store. This
does not call the writer again:

```bash
python3 ../scripts/run_write_ablation.py \
  --env ../.env \
  --output-root ../outputs/native_no_ksv_qa_smoke \
  --add-model <exact-model-id-from-run-manifest> \
  --schemes refine_v2_coverage_chain \
  --jobs locomo_conv1 \
  --modes memory_only \
  --topk 30 \
  --downstream-concurrency 1 \
  --max-questions 1 \
  --import-add-run <ADD_ROOT>
```

After the smoke succeeds, remove `--max-questions 1` for the full job. Partial
runs created with `--max-units` are deliberately rejected by both SFT export and
QA import.
