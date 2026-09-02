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

## Online service startup

The deployed online service lives at:

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
```

The online API is not started by `run_round2.py`. It is managed by user-level
systemd services:

| Service | Port | Purpose |
| --- | ---: | --- |
| `memory-service.service` | `18080` | Main FastAPI API: auth, write, retrieve, persist, response |
| `memory-writer-opus-9b.service` | `18081` | writer worker for `opus-9b-step42`, GPU `0` |
| `memory-writer-opus-27b.service` | `18082` | writer worker for `opus-27b-step56-4shards`, GPU `1` |
| `memory-writer-qwen35-9b.service` | `18083` | writer worker for `qwen3.5-9b`, GPU `2` |
| `memory-writer-qwen35-27b.service` | `18084` | writer worker for `qwen3.5-27b`, GPU `3` |
| `memory-writer-qwen-9b-dpo.service` | `18085` | writer worker for `qwen-9b-dpo`, GPU `7` |
| `memory-tunnel.service` | public HTTPS | Cloudflare tunnel to `http://127.0.0.1:18080` |

### Start everything

On the server:

```bash
systemctl --user daemon-reload
systemctl --user start memory-service.service
systemctl --user start memory-tunnel.service
```

`memory-service.service` has `Requires=` dependencies on all writer workers, so
starting the main service also starts the five writer workers.

If you want the service to come back after reboot:

```bash
systemctl --user enable memory-service.service
systemctl --user enable memory-tunnel.service
```

If user services stop after logout, enable lingering once from an account with
permission:

```bash
loginctl enable-linger liangjing
```

### Stop / restart

```bash
systemctl --user stop memory-tunnel.service
systemctl --user stop memory-service.service
```

Restart after code or environment changes:

```bash
systemctl --user restart memory-service.service
systemctl --user restart memory-tunnel.service
```

Restart one writer worker after changing its model/card:

```bash
systemctl --user restart memory-writer-opus-27b.service
```

### Health checks

Main API:

```bash
curl -sS http://127.0.0.1:18080/health | python3 -m json.tool
```

Writer workers:

```bash
for port in 18081 18082 18083 18084 18085; do
  echo "port=$port"
  curl -sS "http://127.0.0.1:${port}/health" | python3 -m json.tool
done
```

The main health response lists `available_writer_models`, active model,
worker endpoints, and backend. Each worker health response lists its
`writer_model`, `writer_model_path`, `port`, and `cuda_visible_devices`.

### Public URL

The public URL is emitted by Cloudflare tunnel logs:

```bash
grep -Eo 'https://[-a-zA-Z0-9]+\.trycloudflare\.com' logs/tunnel.log | tail
```

Current temporary tunnel domains can change after restart. If external curl
stops working, check this log first.

### Required environment

The main service reads `.env` and `.service.env` from the service directory.
Important variables:

| Variable | Meaning |
| --- | --- |
| `MEMORY_API_KEY` | Bearer token expected by `/v1/memory/process` |
| `MEMORY_DATA_DIR` | Usually `data/`; stores `store.json` and `sessions.jsonl` |
| `EMBEDDING_API_KEY` / `OPENAI_EMBEDDING_API_KEY` | Embedding endpoint key |
| `EMBEDDING_API_BASE` / `OPENAI_EMBEDDING_API_BASE` | OpenAI-compatible embedding endpoint |
| `EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL` | Embedding model name |
| `WRITER_ENDPOINT_*` | Routes each `writer_model` to its worker HTTP endpoint |
| `REMOTE_WRITER_TIMEOUT_S` | Timeout for one writer call, currently usually `900` |

Writer worker model paths and GPU assignment are defined in:

```bash
~/.config/systemd/user/memory-writer-*.service
```

### Smoke request

Use the current tunnel URL from `logs/tunnel.log`, then:

```bash
curl -X POST \
  'https://<current-trycloudflare-domain>/v1/memory/process' \
  -H 'Authorization: Bearer <API_KEY>' \
  -H 'Content-Type: application/json' \
  --max-time 300 \
  -d '{
    "memory_id": "smoke_story_001",
    "request_id": "turn_0001",
    "current_session": "用户设定：阿岚是海边灯塔守夜人，她随身带一枚银色罗盘。",
    "history_session": "前情：雾潮每晚升起，灯塔顶层传来旧电台声。",
    "query": "阿岚的职业和随身物是什么？",
    "writer_model": "opus-27b-step56-4shards"
  }'
```

Field reminder:

- `memory_id` is the memory library / project / story. Keep it the same across
  turns if they belong to the same story.
- `request_id` is one call / one turn. It is used for logs and generated
  source IDs.
- `retrieved_memory_text` is the easiest response field to pass downstream.
- Full artifacts are written under `data/<memory_id>/` and `logs/`.

### Logs and artifacts

```bash
tail -n 20 logs/requests.jsonl
tail -n 80 logs/service.log
tail -n 80 logs/tunnel.log
tail -n 80 logs/writer-opus-27b-step56-4shards.log
```

Persistent output locations:

| Path | Meaning |
| --- | --- |
| `data/<memory_id>/store.json` | Long-lived memory store for that project |
| `data/<memory_id>/sessions.jsonl` | One row per request: inputs, writer facts, errors |
| `logs/requests.jsonl` | Full responses and request timing |
| `logs/service.log` | Main API logs |
| `logs/writer-*.log` | Worker logs |
| `logs/tunnel.log` | Public tunnel logs |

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
  --model <trained-no-ksv-model>
```
