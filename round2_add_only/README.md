# Round2 Add-only portable bundle

这个目录用于在另一台机器上**只完成 Round2 记忆写入**，然后把写入产物带回原实验仓库做统一 QA 测评。它是自包含快照，不依赖原仓库，也不会运行 search / answer / judge。

> 这里的 `add-only` 指“只跑 Add/Writer 阶段”，不是“禁止 UPDATE”。模型每个 session 输出一组 flat facts；本地代码仍会依据检索到的旧 parent 与 `(bucket_type, bucket_key, fact_key)` 把事实组装成 ADD 或 UPDATE。强制全部 ADD 会改变 Round2，不能与历史结果公平比较。

## 1. 固定数据范围

| 数据集 | job | session | message | 后续 QA（writer 不可见） |
|---|---|---:|---:|---:|
| LoCoMo | `locomo_conv1` | 19 | 419 | 138 |
| LoCoMo | `locomo_conv2` | 19 | 369 | 72 |
| HaluMem | `halumem_user0` | 65 | 2,806 | 164 |
| HaluMem | `halumem_user1` | 77 | 3,242 | 188 |
| 小说 | `story_trace1` | 75 | 149 | 21 |
| 小说 | `story_trace3` | 71 | 141 | 38 |
| 小说 | `story_trace5` | 44 | 87 | 33 |
| 小说 | `story_trace6` | 48 | 95 | 85 |
| **总计** | **8 jobs** | **418** | **7,308** | **739** |

输入在 `data/conversations/*.json`；`data/dataset_manifest.json` 记录来源索引、conversation ID、数量和 SHA-256。每份 conversation 文件同时保留 `questions` 供回传后核对评测范围，但 runner 只加载 `units`，绝不把 question、gold answer 或 evidence 放进 writer prompt。

HaluMem 的 `memory_points` 与 `persona_info` 没有进入这个写入包，避免把标注/侧信息泄漏给 writer。小说使用今天先验处理后的 `trace_qa_new/refined/story_refined.json`：第一条 assistant narration 单独为 S1，随后每组 user + assistant 为一个 session；trace6 已包含 consistency QA。

## 2. Round2 到底怎么写

每个 conversation 内严格按 session 顺序执行，conversation 之间可并行：

1. 将当前 session 的所有消息文本换行拼接成 retrieval query。
2. 对当前累计 memory store 的每个 parent 建立文本表示：`bucket_type: bucket_key` + 全部 child text。
3. 用 embedding 做 cosine 检索，阈值 `0.6`；按六个 bucket 分组，每桶保留 Top-5。
4. writer prompt 同时看到：检索到的历史 memory、最近 2 个原文 session、当前原文 session。
5. 每个 session 使用**一个 coordinated Round2 prompt / 一次逻辑 writer 调用**，在同一个 `{"facts": [...]}` 里给六桶分配事实；不是每桶单独调用一次。接口返回空或 JSON 损坏时，解析层会用相同 prompt 重试一次。
6. 模型输出 flat fact：`bucket_type, bucket_key, fact_key, kind, status, validity, text, source_ids`。模型不输出 UUID、parent/child wrapper 或 ADD/UPDATE action。
7. 代码按 key 查找已检索 parent/child，生成 parent-child operation，分配 UUID、合并历史 `source_ids`，并计算 `anchor_time/resolved_time`。
8. 每个 session 后原子写 checkpoint；中断后用同一个 `--run-name` 重跑会从下一个未完成 session 继续。

六桶为 `profile / timeline / preference / relationship / evidence / list`。一般对话使用 `prompts/general/`；四条小说自动使用 `prompts/story/`，其中明确说明 speakerA 是玩家输入、speakerB 是叙事引擎，第二人称与角色对白需要按互动小说语义归因。

## 3. 环境准备

要求 Python 3.10+，只用标准库，不需要 `pip install`。

```bash
cd round2_add_only
cp .env.example .env
```

填写 `.env`：

```dotenv
ADD_API_KEY=...
ADD_API_BASE=https://your-chat-endpoint/v1
EMBEDDING_API_KEY=...
EMBEDDING_API_BASE=https://your-embedding-endpoint/v1
EMBEDDING_MODEL=text-embedding-v4
```

不要把 `.env` 发回，也不要把 key 写到命令行、日志或 README。

先验证输入和程序：

```bash
python3 validate_bundle.py
python3 tests/offline_smoke.py
python3 run_add_only.py \
  --model your-model-id \
  --run-name dry_plan \
  --dry-run
```

`offline_smoke.py` 不访问网络，会用两个 session 验证 prompt 拼装、parent 检索、第一次 ADD、第二次 UPDATE、source 合并、checkpoint 和 final store。

## 4. 正式运行

4o-mini 示例：

```bash
python3 run_add_only.py \
  --model gpt-4o-mini \
  --run-name gpt4o_mini_round2 \
  --workers 4
```

Opus 示例（模型 ID 以目标 endpoint 实际暴露的名字为准）：

```bash
python3 run_add_only.py \
  --model claude-opus-4-7 \
  --run-name opus_round2 \
  --workers 2
```

Qwen non-thinking 示例：

```bash
python3 run_add_only.py \
  --model Qwen/Qwen3.5-27B \
  --run-name qwen35_27b_round2 \
  --workers 2 \
  --enable-thinking false
```

默认写入参数与此前 4o/Opus Round2 主实验一致：`temperature=0`、`max_tokens=4096`、无 JSON mode、无 repetition penalty。`--enable-thinking` 默认为 `auto`（请求中不发送该字段）；只有需要显式关闭 thinking 的 Qwen endpoint 才传 `false`。若响应 `finish_reason=length`，runner 会拒绝截断 JSON，不会把它当成成功 session。

可以只跑部分 job：

```bash
python3 run_add_only.py \
  --model claude-opus-4-7 \
  --run-name opus_round2 \
  --jobs locomo_conv1,locomo_conv2,halumem_user0,halumem_user1 \
  --workers 2
```

可以先做真实接口 smoke：

```bash
python3 run_add_only.py \
  --model claude-opus-4-7 \
  --run-name opus_round2 \
  --jobs locomo_conv1 \
  --max-units 1 \
  --workers 1
```

确认后去掉 `--max-units` 并保持同一个 run name，程序会从 unit 2 接着跑，而不是重做 unit 1。不要修改 prompt、threshold、Top-K、history window 或 max token 后继续复用同一 checkpoint；参数要变时请换新 run name。

## 5. 输出与断点

输出位于 `outputs/<run-name>/<job>/`：

- `final_store.json`：后续 QA 最需要的最终 parent-child memory store。
- `checkpoint.json`：包含完整 store 和 `next_unit_index`；状态必须是 `completed`。
- `sessions/*.json`：每个 session 的 retrieved memory、归一化 operation、错误与计数，一 session 一文件，不会重复 dump 三份。
- `traces/*.json`：实际 prompt、模型原始文本输出、finish reason、usage 和耗时；接口重试会体现为 `call02`。
- `run_manifest.json`：输入/prompt hash、模型名和运行参数，不含 key。
- `summary.json`：单 job 汇总；`outputs/<run-name>/summary.json` 是整批进度。

如果进程中断，直接重复原命令。checkpoint 在每个成功处理的 session 后原子替换，已完成的 session 不会重跑。若同一个 run name 的 checkpoint 使用了不同 model，runner 会拒绝继续，防止混写。

## 6. 完成检查与回传

全部结束后运行：

```bash
python3 validate_bundle.py --output-run outputs/opus_round2
```

验证器会要求 8 个 job 全部完成、session 数匹配、final store ID 唯一、bucket 合法、所有 child 都有可追溯 source，以及 session 中没有记录的 writer/apply error。若只跑某些 job，等 8 个都补齐后再做最终验证。

回传时请给我**整个 run 目录**，至少不能漏掉 `final_store.json`、`checkpoint.json`、`sessions/`、`traces/`、`run_manifest.json` 和两级 `summary.json`。例如：

```bash
tar -czf opus_round2_outputs.tar.gz -C outputs opus_round2
```

不要打包 `.env`。拿回产物后，我会在原机器上复用统一 embedding/search/answer/eval 配置做 QA，对比 writer，不在这台写入机混入下游差异。

## 7. 代码与格式说明

- `run_add_only.py`：便携 runner、并发、checkpoint 与产物协议。
- `code/memory_system/`：从原实验冻结的 JSON 解析、flat-fact 组装、store、semantic retrieval、time normalization 等核心代码。
- `code/source_manifest.json`：冻结代码和 prompt 的来源与 SHA-256。
- `schemas/conversation.schema.json`：输入格式。
- `schemas/final_store.schema.json`：最终 memory store 格式。
- `validate_bundle.py`：输入/输出完整性检查。
- `tests/offline_smoke.py`：无网络行为测试。

注意：`final_store.json` 中 parent 的 `data.action` 是该 parent 最近一次被写入后的运行时状态，不是完整操作历史；逐 session 的真实 ADD/UPDATE 过程应看 `sessions/*.json`。原始模型回答应看 `traces/*.json`，不要只根据 final store 反推模型当时输出。
