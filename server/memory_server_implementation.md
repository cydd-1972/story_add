# Memory Server 实现与使用说明

更新时间：2026-08-28
服务目录：`/home/liangjing/memory_server/round2_add_retrieve_no_ksv`
主服务入口：`service.py`
writer worker 入口：`writer_worker.py`
本说明只描述线上 memory server 的实际实现，不覆盖离线实验 runner 的全量评测逻辑。

## 1. 这个服务做什么

Memory Server 提供一个 HTTP 接口：

```text
POST /v1/memory/process
```

每次调用会完成一整条链路：

```text
外部传入 current_session / history_session / query
  -> 按 memory_id 读取对应记忆库
  -> 用 current_session + query 做写入前检索
  -> 把当前文本、历史文本、检索到的旧记忆交给 writer 模型
  -> 解析 writer 输出的 facts
  -> 服务端覆盖 source_ids，转成 ADD / UPDATE 操作
  -> 写入 store.json 和 sessions.jsonl
  -> 再用 query 检索最新记忆
  -> 返回结构化检索结果 + 可直接给下游的纯文本 memory
  -> 在 requests.jsonl 记录完整返回和耗时
```

所以这个服务不是“只写入”，也不是“只检索”。它是：**写入当前 turn，然后立刻基于 query 从更新后的记忆库里检索并返回**。

## 2. 当前线上架构

主服务是一个 FastAPI 进程，负责鉴权、输入校验、组装 writer 输入、写入存储、检索、返回和记录日志。

当前进程分工：

| 组件 | 端口 | 作用 |
| --- | ---: | --- |
| 主服务 `service.py` | `18080` | 对外 API、写入/检索编排、落盘 |
| writer worker: `opus-9b-step42` | `18081` | 训练后 9B writer |
| writer worker: `opus-27b-step56-4shards` | `18082` | 训练后 27B writer |
| writer worker: `qwen3.5-9b` | `18083` | 未训练 Qwen3.5 9B |
| writer worker: `qwen3.5-27b` | `18084` | 未训练 Qwen3.5 27B |
| writer worker: `qwen-9b-dpo` | `18085` | DPO 版本 writer |
| Cloudflare tunnel | 指向 `18080` | 临时公网入口 |

当前最近一次 tunnel 日志里出现的公网地址：

```text
https://put-exception-cia-queen.trycloudflare.com
```

注意：`trycloudflare.com` 的临时域名可能会随 tunnel 重启变化；如果外部调用突然不通，先看 `logs/tunnel.log` 里的最新地址。

## 3. 模型选择

请求字段 `writer_model` 决定本次写入走哪个模型。

当前可用主键：

| `writer_model` | 模型路径 | worker |
| --- | --- | --- |
| `opus-9b-step42` | `/home/liangjing/memory_server/opus-round2-qwen3_5-9b-step42` | `http://127.0.0.1:18081` |
| `opus-27b-step56-4shards` | `/home/liangjing/memory_server/opus-round2-qwen3_5-27b-step56-4shards` | `http://127.0.0.1:18082` |
| `qwen3.5-9b` | `/home/liangjing/memory_server/Qwen3.5-9B` | `http://127.0.0.1:18083` |
| `qwen3.5-27b` | `/home/liangjing/memory_server/Qwen3.5-27B` | `http://127.0.0.1:18084` |
| `qwen-9b-dpo` | `/home/liangjing/memory_server/qwen-9b-dpo` | `http://127.0.0.1:18085` |

常用别名也能用，例如：

- `default` / `step42` / `9b-step42` -> `opus-9b-step42`
- `step56` / `anita-27b-step56` -> `opus-27b-step56-4shards`
- `qwen-9b` / `qwen/qwen3.5-9b` -> `qwen3.5-9b`
- `qwen-27b` / `qwen/qwen3.5-27b` -> `qwen3.5-27b`

如果不传 `writer_model`，默认使用 `WRITER_MODEL` 环境变量；当前默认是 `opus-9b-step42`。

## 4. 对外接口怎么调

### 4.1 请求

```bash
curl -X POST \
  'https://put-exception-cia-queen.trycloudflare.com/v1/memory/process' \
  -H 'Authorization: Bearer <API_KEY>' \
  -H 'Content-Type: application/json' \
  --max-time 300 \
  -d '{
    "memory_id": "story_project_001",
    "request_id": "turn_0001",
    "current_session": "用户设定：阿岚是海边灯塔守夜人，她随身带一枚银色罗盘。",
    "history_session": "前情：雾潮每晚升起，灯塔顶层传来旧电台声。",
    "query": "阿岚的职业和随身物是什么？",
    "writer_model": "opus-27b-step56-4shards"
  }'
```

### 4.2 字段含义

| 字段 | 必填 | 含义 | 代码里的处理 |
| --- | --- | --- | --- |
| `memory_id` | 建议必填 | 一个记忆库 / 一个项目 / 一个故事线。相同 `memory_id` 会持续写进同一个 store。 | 用作 `data/<memory_id>/` 目录名；只允许字母、数字、`_`、`-`，最长 128。 |
| `request_id` | 可选但强烈建议填 | 单次调用 ID，一般对应一个 turn。 | 不填时服务端生成 UUID；会进入 source_id 和日志。 |
| `current_session` | 必填 | 本轮新输入文本。对互动小说可放当前 turn 的用户输入、当前正文、或客户端拼好的当前窗口。 | 作为本轮唯一 source message 写入 source store，source_id 为 `<memory_id>_<request_id>:current`。 |
| `history_session` | 可选 | 最近历史上下文。 | 只传给 writer 辅助判断，不作为本轮 source_id 落入事实证据。 |
| `query` | 必填 | 写入完成后立即检索的问题。 | 写入后对最新 store 做 dense retrieval，并生成返回。 |
| `writer_model` | 可选 | 指定哪个 writer 模型写入。 | 先解析别名，再路由到对应 worker endpoint。 |

最容易混的两个字段：

- `memory_id` = 记忆库 / 项目 / 故事。想让 50 个 turn 写进同一个故事，就 50 次请求都用同一个 `memory_id`。
- `request_id` = 单次请求 / 单个 turn。它不是项目 ID，主要用于日志追踪和 source_id。

## 5. 返回长什么样

一次成功调用会返回类似结构：

```json
{
  "timestamp": "2026-08-28T02:19:59.421864+00:00",
  "request_id": "turn_0001",
  "memory_id": "story_project_001",
  "writer_model": "opus-27b-step56-4shards",
  "writer_model_path": "http://127.0.0.1:18082",
  "writer_backend": "remote-http",
  "written_facts": 4,
  "retrieved_memory_content": {
    "profile": [],
    "timeline": [
      {
        "score": 0.696,
        "memory": {
          "bucket_type": "timeline",
          "subject_key": "alan",
          "facts": [
            {
              "predicate_key": "identity.occupation",
              "text": "阿岚是海边灯塔守夜人。",
              "source_ids": ["story_project_001_turn_0001:current"]
            }
          ]
        }
      }
    ],
    "preference": [],
    "relationship": [],
    "evidence": [],
    "list": []
  },
  "retrieved_memory_text": "[timeline]\n- subject=alan score=0.6960\n  - identity.occupation: 阿岚是海边灯塔守夜人。",
  "errors": [],
  "timings_ms": {
    "prewrite_retrieval_ms": 6994.689,
    "write_inference_ms": 26907.432,
    "persist_ms": 9.355,
    "query_retrieval_ms": 796.519,
    "total_ms": 34711.894
  }
}
```

下游如果只想拿“给模型看的记忆文本”，优先用：

```json
"retrieved_memory_text"
```

如果下游需要自己渲染、过滤 bucket、看相似度或追 source，则用：

```json
"retrieved_memory_content"
```

## 6. 写入是怎么实现的

核心代码在 `service.py::process_request()`。

### 6.1 读取当前记忆库

```text
store = MemoryStore.load(data/<memory_id>/store.json)
turn = len(store.sources) + 1
```

如果 `store.json` 不存在，会创建空 store。

### 6.2 构造当前 source

服务把 `current_session` 包成一个 `AdaptedUnit`，并生成本轮 source message：

```text
unit_id = <memory_id>_<request_id>
source_id = <unit_id>:current
role = user
text = current_session
```

然后执行：

```text
store.add_sources(source_messages(unit))
```

这一步保证后续写入的 memory fact 都能指向服务端认可的 source。

### 6.3 写入前检索

服务先用：

```text
current_session + "\n" + query
```

对当前 store 做一次 dense retrieval。这个结果会传给 writer，帮助它决定该 ADD 还是 UPDATE。

检索配置：

| 参数 | 当前值 / 默认 |
| --- | --- |
| bucket | `profile / timeline / preference / relationship / evidence / list` |
| threshold | `RETRIEVAL_THRESHOLD`，默认 `0.6` |
| top_k | `RETRIEVAL_TOP_K`，默认 `5` |
| embedding endpoint | `EMBEDDING_API_BASE` / `OPENAI_EMBEDDING_API_BASE` |
| embedding model | `EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL` / 默认 `text-embedding-v4` |
| embedding max input | `4000` chars |
| embedding batch size | `4` |
| timeout / retry | `180s` / `10` retries |

### 6.4 组装 writer 输入

writer 收到的 user JSON 大致是：

```json
{
  "dataset_context": {
    "dataset": "story",
    "service_memory_id": "story_project_001",
    "writer_model": "opus-27b-step56-4shards"
  },
  "speaker_semantics": {
    "speaker_a": "user",
    "speaker_b": "assistant"
  },
  "history_turns": [
    { "text": "..." }
  ],
  "current_turn": {
    "unit_id": "story_project_001_turn_0001",
    "unit_type": "session",
    "messages": [
      {
        "source_id": "story_project_001_turn_0001:current",
        "speaker": "user",
        "text": "..."
      }
    ],
    "metadata": { "turn": 1 }
  },
  "retrieved_memory_by_bucket": {
    "profile": [],
    "timeline": [],
    "preference": [],
    "relationship": [],
    "evidence": [],
    "list": []
  }
}
```

system prompt 来自：

```text
prompts/no_ksv/prompt.txt
```

服务端额外加了一条约束：没有明确 anchor date 时，不要把相对日期强行转成具体日历日期。

### 6.5 writer 输出格式

writer 应输出一个 JSON object，核心字段是 `facts`：

```json
{
  "facts": [
    {
      "bucket_type": "timeline",
      "subject_key": "alan",
      "predicate_key": "identity.occupation",
      "text": "阿岚是海边灯塔守夜人。",
      "source_ids": ["..."]
    }
  ]
}
```

当前线上采用 no-KSV 训练口径：模型不需要输出 `kind/status/validity`。

### 6.6 坏 JSON 补救

`transformers_writer.py::parse_facts()` 会做几层补救：

1. 去掉 ```json code fence；
2. 从输出里截取第一个 JSON object / array；
3. 尝试补齐被截断的括号和引号；
4. 如果顶层是 array，则包装成 `{ "facts": [...] }`；
5. 如果仍失败，返回空 facts，并在 `errors` 里记录 parse error。

这能救一部分格式坏掉或尾部截断的输出，但救不了语义错误。

### 6.7 服务端覆盖 source_ids

即使模型输出了自己的 `source_ids`，服务端也会覆盖成当前 turn 的 source：

```text
source_ids = [<memory_id>_<request_id>:current]
```

原因是线上只允许本轮写入 facts 绑定到服务端真实收到的 `current_session`，避免模型编造 source。

如果发生覆盖，`errors` 里会出现类似：

```text
source_ids_overridden: 8 facts
```

这不一定是失败，只是提示模型输出的 source_ids 被服务端替换。

### 6.8 ADD / UPDATE

服务把 flat facts 按：

```text
(bucket_type, subject_key)
```

分组，转换为 `MemoryRecord` 操作。

判断规则：

- 如果同 bucket 下已有相同 `subject_key` 的 parent memory，则 UPDATE。
- 否则 ADD 新 parent memory。
- 同一个 parent 内，如果已有相同 `predicate_key` 的 child，则更新该 child。
- 更新 child 时不会丢历史 `source_ids`，而是 merge。

只有满足这些条件的 fact 才会真正落盘：

```text
bucket_type in 六个 bucket
subject_key 非空
predicate_key 形如 xxx.yyy
text 非空
source_ids 非空
```

## 7. 检索是怎么实现的

检索代码在：

```text
service.py::retrieve()
code/memory_system/semantic.py::SemanticMemoryRetriever
```

检索对象是 parent memory，而不是每条 child fact 单独检索。

每个 parent memory 的 embedding 文本是：

```text
<bucket_type>: <bucket_key>
<child_1.text>
<child_2.text>
...
```

流程：

1. 对 query 做 embedding；
2. 对 store 中缺 embedding 的 parent memory 做 embedding；
3. 计算 query 和每个 parent memory 的 cosine similarity；
4. 只保留分数大于等于 threshold 的结果；
5. 每个 bucket 内按分数降序取 top-k；
6. 清理成 `retrieved_memory_content`；
7. 再渲染成 `retrieved_memory_text`。

注意：当前 `embedding_cache` 是内存缓存，不写进 `store.json`。主服务重启后会重新计算 parent memory embeddings。

## 8. 产物在哪里

所有服务产物都在：

```text
/home/liangjing/memory_server/round2_add_retrieve_no_ksv/
```

核心产物：

| 路径 | 内容 |
| --- | --- |
| `data/<memory_id>/store.json` | 该 memory_id 的长期记忆库本体。 |
| `data/<memory_id>/sessions.jsonl` | 每次调用的原始输入、writer_model、writer_facts、errors。 |
| `logs/requests.jsonl` | 每次 HTTP 调用后的完整 response，包括 retrieved memory 和 timings。 |
| `logs/service.log` | 主服务运行日志。 |
| `logs/writer-*.log` | 各个 writer worker 的运行日志。 |
| `logs/tunnel.log` | Cloudflare tunnel 日志，公网 URL 从这里找。 |

### 8.1 `store.json` 长什么样

```json
{
  "memories": [
    {
      "id": "parent_xxx",
      "data": {
        "bucket_type": "timeline",
        "bucket_key": "alan",
        "action": "UPDATE",
        "content": [
          {
            "id": "child_xxx",
            "text": "阿岚是海边灯塔守夜人。",
            "source_ids": ["story_project_001_turn_0001:current"],
            "source_id": "story_project_001_turn_0001:current",
            "predicate_key": "identity.occupation",
            "anchor_time": "UNKNOWN",
            "resolved_time": "UNKNOWN"
          }
        ]
      }
    }
  ],
  "sources": {
    "story_project_001_turn_0001:current": {
      "id": "story_project_001_turn_0001:current",
      "turn": 1,
      "role": "user",
      "text": "用户设定：阿岚是海边灯塔守夜人...",
      "session_id": "story_project_001_turn_0001"
    }
  }
}
```

### 8.2 `sessions.jsonl` 长什么样

一行就是一次 `/v1/memory/process`：

```json
{
  "request_id": "turn_0001",
  "current_session": "...",
  "history_session": "...",
  "query": "...",
  "writer_model": "opus-27b-step56-4shards",
  "writer_model_path": "http://127.0.0.1:18082",
  "writer_backend": "remote-http",
  "writer_facts": [
    {
      "bucket_type": "timeline",
      "subject_key": "alan",
      "predicate_key": "identity.occupation",
      "text": "阿岚是海边灯塔守夜人。",
      "source_ids": ["story_project_001_turn_0001:current"]
    }
  ],
  "errors": []
}
```

这个文件最适合查“某个 turn 到底写入了什么”。

### 8.3 `requests.jsonl` 长什么样

一行通常是完整 response，紧跟一行 HTTP middleware 记录：

```json
{
  "timestamp": "2026-08-28T02:19:59.421864+00:00",
  "request_id": "turn_0001",
  "memory_id": "story_project_001",
  "writer_model": "opus-27b-step56-4shards",
  "written_facts": 4,
  "retrieved_memory_content": {},
  "retrieved_memory_text": "...",
  "errors": [],
  "timings_ms": {
    "prewrite_retrieval_ms": 6994.689,
    "write_inference_ms": 26907.432,
    "persist_ms": 9.355,
    "query_retrieval_ms": 796.519,
    "total_ms": 34711.894
  }
}
```

```json
{
  "timestamp": "2026-08-28T02:19:59.423027+00:00",
  "event": "http_request",
  "method": "POST",
  "path": "/v1/memory/process",
  "status_code": 200,
  "elapsed_ms": 34720.616
}
```

这个文件最适合查“服务整体耗时”和“调用有没有 500/400/401”。

## 9. 错误和状态码

| 状态码 | 常见原因 |
| ---: | --- |
| `200` | 成功。注意 `errors` 可能仍包含 parse repair / source override 提示。 |
| `400` | `writer_model` 不认识。 |
| `401` | `Authorization: Bearer <API_KEY>` 缺失或不匹配。 |
| `422` | 请求 JSON 字段不满足 Pydantic 校验，例如 `current_session` 或 `query` 为空、`memory_id` 含非法字符。 |
| `500` | writer worker 超时/报错、模型路径不存在、embedding 失败、落盘异常等。 |

排查顺序：

1. `curl http://127.0.0.1:18080/health` 看主服务；
2. `curl http://127.0.0.1:18081/health` 到 `18085` 看各 worker；
3. 看 `logs/requests.jsonl` 对应 request 的 `errors` 和 `timings_ms`；
4. 看 `logs/writer-<model>.log`；
5. 看 `logs/service.log`；
6. 如果外网不通，看 `logs/tunnel.log` 的最新地址。

## 10. 并发行为

服务对同一个 `memory_id` 使用一个 `asyncio.Lock`：

```text
same memory_id -> 串行写入
different memory_id -> 可以并行处理
```

这样可以避免同一个记忆库同时读写 `store.json` 导致覆盖。

由于 writer 是独立 worker，不同模型可以同时被调用；同一个 worker 内部也有 lock，会串行跑该模型的推理，避免同一张卡上多个生成互相挤爆。

## 11. 当前实现边界

- 当前只把 `current_session` 作为本轮 source 落入 store；`history_session` 只辅助 writer，不会成为本轮 fact 的 source。
- 检索是 parent-level dense retrieval，不是 child-level fact retrieval；一个 parent 下 child 太多时，可能出现相关 fact 被同 parent 其他文本稀释的问题。
- `retrieved_memory_text` 是给下游模型直接看的文本；它不是完整审计记录，完整审计要看 `retrieved_memory_content` 或 `store.json`。
- `source_ids_overridden` 是预期行为，不代表写入失败。
- 如果 writer 输出英文，服务不会自动翻译；这属于模型输出分布问题，不是返回层改写。

## 12. 如何启动这个服务

线上服务不是用 `run_round2.py` 启动的。`run_round2.py` 是离线实验 runner；真正对外提供接口的是 `service.py`，并且当前通过用户级 systemd 管理。

服务目录：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
```

### 12.1 当前有哪些 systemd 服务

| systemd 服务 | 端口 | 作用 | GPU |
| --- | ---: | --- | ---: |
| `memory-service.service` | `18080` | 主 FastAPI 服务；负责鉴权、写入、检索、落盘、返回 | 不直接占卡 |
| `memory-writer-opus-9b.service` | `18081` | `opus-9b-step42` writer worker | `0` |
| `memory-writer-opus-27b.service` | `18082` | `opus-27b-step56-4shards` writer worker | `1` |
| `memory-writer-qwen35-9b.service` | `18083` | `qwen3.5-9b` writer worker | `2` |
| `memory-writer-qwen35-27b.service` | `18084` | `qwen3.5-27b` writer worker | `3` |
| `memory-writer-qwen-9b-dpo.service` | `18085` | `qwen-9b-dpo` writer worker | `7` |
| `memory-tunnel.service` | 对外 HTTPS | Cloudflare tunnel，把公网请求转到 `127.0.0.1:18080` | 不占卡 |

这些 unit 文件在：

```bash
~/.config/systemd/user/
```

主服务 `memory-service.service` 依赖五个 writer worker，所以启动主服务时会自动拉起 worker。

### 12.2 一键启动主服务和公网 tunnel

在服务器上执行：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
systemctl --user daemon-reload
systemctl --user start memory-service.service
systemctl --user start memory-tunnel.service
```

如果想让服务在机器重启后自动恢复：

```bash
systemctl --user enable memory-service.service
systemctl --user enable memory-tunnel.service
```

如果用户退出登录后 user service 会停，需要让管理员或有权限账号执行一次：

```bash
loginctl enable-linger liangjing
```

### 12.3 停止和重启

停止对外入口和主服务：

```bash
systemctl --user stop memory-tunnel.service
systemctl --user stop memory-service.service
```

改了代码、`.env`、`.service.env` 后重启：

```bash
systemctl --user restart memory-service.service
systemctl --user restart memory-tunnel.service
```

如果只改了某个模型 worker 的卡或模型路径，可以单独重启对应 worker，例如：

```bash
systemctl --user restart memory-writer-opus-27b.service
```

### 12.4 查看服务状态

看 systemd 状态：

```bash
systemctl --user status memory-service.service
systemctl --user status memory-tunnel.service
systemctl --user status memory-writer-opus-9b.service
systemctl --user status memory-writer-opus-27b.service
systemctl --user status memory-writer-qwen35-9b.service
systemctl --user status memory-writer-qwen35-27b.service
systemctl --user status memory-writer-qwen-9b-dpo.service
```

看进程：

```bash
ps -eo pid,ppid,cmd | grep -E 'uvicorn|writer_worker|cloudflared' | grep -v grep
```

正常情况下应该能看到：

- 一个 `service:app` 主服务，端口 `18080`；
- 五个 `writer_worker:app` worker，端口 `18081` 到 `18085`；
- 一个 `cloudflared tunnel`。

### 12.5 健康检查

主服务：

```bash
curl -sS http://127.0.0.1:18080/health | python3 -m json.tool
```

主服务健康返回会包含：

- `status`
- `default_writer_model`
- `active_writer_model`
- `available_writer_models`
- `writer_endpoints`
- `writer_backend`

逐个检查 writer worker：

```bash
for port in 18081 18082 18083 18084 18085; do
  echo "port=$port"
  curl -sS "http://127.0.0.1:${port}/health" | python3 -m json.tool
done
```

每个 worker 健康返回会包含：

- `writer_model`
- `writer_model_path`
- `port`
- `cuda_visible_devices`

这一步能确认“模型是否加载起来”和“这个 worker 当前指定的是哪张卡”。

### 12.6 找公网 URL

公网 URL 来自 Cloudflare tunnel 日志：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
grep -Eo 'https://[-a-zA-Z0-9]+\.trycloudflare\.com' logs/tunnel.log | tail
```

当前历史日志里出现过：

```text
https://put-exception-cia-queen.trycloudflare.com
```

注意：`trycloudflare.com` 是临时域名，tunnel 重启后可能变化。外部说 curl 不通时，第一步先重新查 `logs/tunnel.log`。

### 12.7 启动后做一次 smoke test

把 `<current-trycloudflare-domain>` 换成 `logs/tunnel.log` 里的当前 URL，把 `<API_KEY>` 换成服务密钥：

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

返回里重点看：

- `written_facts` 是否大于 0；
- `retrieved_memory_text` 是否有可用记忆；
- `errors` 是否为空，或只有 `source_ids_overridden` 这类可接受提示；
- `timings_ms.total_ms` 总耗时；
- `writer_model` 是否是请求指定的模型。

### 12.8 必要环境变量

主服务会读取服务目录下的 `.env` 和 `.service.env`。

常用变量：

| 变量 | 作用 |
| --- | --- |
| `MEMORY_API_KEY` | `/v1/memory/process` 的 Bearer Token |
| `MEMORY_DATA_DIR` | 记忆产物目录，当前通常是 `data/` |
| `EMBEDDING_API_KEY` / `OPENAI_EMBEDDING_API_KEY` | embedding 服务密钥 |
| `EMBEDDING_API_BASE` / `OPENAI_EMBEDDING_API_BASE` | OpenAI-compatible embedding endpoint |
| `EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL` | embedding 模型名 |
| `WRITER_ENDPOINT_OPUS_9B_STEP42` | `opus-9b-step42` worker 地址 |
| `WRITER_ENDPOINT_OPUS_27B_STEP56_4SHARDS` | `opus-27b-step56-4shards` worker 地址 |
| `WRITER_ENDPOINT_QWEN3_5_9B` | `qwen3.5-9b` worker 地址 |
| `WRITER_ENDPOINT_QWEN3_5_27B` | `qwen3.5-27b` worker 地址 |
| `WRITER_ENDPOINT_QWEN_9B_DPO` | `qwen-9b-dpo` worker 地址 |
| `REMOTE_WRITER_TIMEOUT_S` | 主服务等待 worker 生成的超时时间，当前通常是 `900` 秒 |
| `REMOTE_WRITER_READY_TIMEOUT_S` | 主服务启动时等待 worker ready 的时间 |

各 worker 的模型路径和卡号不主要写在 `.service.env`，而是写在对应 systemd unit 里，例如：

```text
~/.config/systemd/user/memory-writer-opus-27b.service
```

里面会有：

```text
Environment=MODEL_PATH=/home/liangjing/memory_server/opus-round2-qwen3_5-27b-step56-4shards
Environment=WRITER_MODEL_KEY=opus-27b-step56-4shards
Environment=MEMORY_WORKER_PORT=18082
Environment=CUDA_VISIBLE_DEVICES=1
```

所以如果要“指定卡”，本质上是改对应 worker unit 里的 `CUDA_VISIBLE_DEVICES`，然后重启这个 worker 和主服务。

### 12.9 手工启动备用方式

正常不要用这个，优先用 systemd。只有调试时才手工启动。

主服务手工启动脚本：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
./start_service.sh
```

某个 worker 的手工启动示例：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
export MODEL_PATH=/home/liangjing/memory_server/opus-round2-qwen3_5-27b-step56-4shards
export WRITER_MODEL_KEY=opus-27b-step56-4shards
export MEMORY_WORKER_PORT=18082
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH=/home/liangjing/miniconda3/envs/memory-transformers/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export WRITER_CACHE_IMPLEMENTATION=static
export WRITER_WARMUP=0
/home/liangjing/miniconda3/envs/memory-transformers/bin/python -m uvicorn writer_worker:app \
  --host 127.0.0.1 \
  --port 18082 \
  --workers 1 \
  --timeout-keep-alive 300
```

公网 tunnel 手工启动示例：

```bash
export HTTPS_PROXY=http://127.0.0.1:17897
/home/liangjing/bin/cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:18080
```

## 13. 最小运维命令

在服务器上：

```bash
cd /home/liangjing/memory_server/round2_add_retrieve_no_ksv
curl -sS http://127.0.0.1:18080/health | python3 -m json.tool
tail -n 20 logs/requests.jsonl
tail -n 80 logs/tunnel.log
find data -maxdepth 2 -name sessions.jsonl | sort
```

查某个项目最近写入：

```bash
tail -n 5 data/<memory_id>/sessions.jsonl | python3 -m json.tool
```

查某个项目长期记忆：

```bash
python3 -m json.tool data/<memory_id>/store.json | less
```
