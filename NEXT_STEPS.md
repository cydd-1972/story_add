# NEXT STEPS: Story Add 写入消融评测

> 这份文件记录的是 2026-07-26 写入消融阶段的过程状态。当前交接请先看 [`docs/交接说明_2026-08-21.md`](docs/交接说明_2026-08-21.md)；其中的 Round2 主矩阵、key-clean/no-KSV 结果和目录规则已经更新。

## 当前目标

基于 `前序测评结果.md`，只优化 Add 写入侧：prompt、bucket 类型、bucket 分类、写入格式。评测要求：

- Add 写入模型：`gpt-4o-mini`
- Retrieval：`dense`
- 下游 Search / Answer / Eval：保持 default，只改写入侧
- 至少探索 5 个方案；当前已实现 6 个方案 + 可选 baseline

## 已完成改动

### 1. 动态 bucket 支持

已修改：

- `memory_system/models.py`
  - `BucketType` 从固定 Literal 改为 `str`
  - 允许 `profile/timeline/evidence/list/...` 这类新增 bucket

- `memory_system/benchmark_runner.py`
  - 新增 `V6_BUCKET_TYPES`
  - runner 初始化时读取动态 bucket 列表
  - Add 阶段按动态 bucket 遍历 writer
  - run timings 记录 bucket_types

- `memory_system/prompts.py`
  - 保留默认四桶 prompt 映射
  - 新增动态 prompt 文件规则：未知 bucket 自动读取 `<bucket>_bucket_prompt.txt`

- `memory_system/semantic.py`
  - `SemanticMemoryRetriever` 支持动态 bucket_types

### 2. 自动化消融脚本

新增：

- `scripts/run_write_ablation.py`

默认方案：

| Scheme | Buckets | 目的 |
| --- | --- | --- |
| `atomic_cards` | `person,location,event,item` | 原子 QA 证据卡，补 LoCoMo 短事实 |
| `timeline_state` | `person,location,event,item` | 强化状态变化、as-of、相对时间 |
| `negation_lists` | `person,location,event,item` | 显式 negative_fact + list_membership |
| `evidence_dense` | `person,location,event,item` | 面向 dense retrieval 的关键词/原文证据 |
| `qa_capability_4bucket` | `person,location,event,item` | 四桶重新解释成 QA 能力分工 |
| `capability_6bucket` | `profile,timeline,preference,relationship,evidence,list` | 改成六个 QA 能力 bucket |

可加 `--include-baseline` 跑原始四桶对照。

### 3. 文档

已新增/更新：

- `写入消融方案.md`
- `README.md`
- `.env.example`

## 已验证

这些命令已通过：

```bash
python3 -m py_compile memory_system/*.py scripts/*.py
```

```bash
python3 scripts/run_write_ablation.py \
  --dry-run \
  --jobs locomo_conv1 \
  --modes memory_only \
  --max-units 1 \
  --max-questions 1
```

无 API 单元验证也通过：新增 bucket 类型可解析和序列化。

## 当前阻塞点

本地没有 `.env`，且环境变量里没有 API key。真实评测还没跑。

检测到缺少：

- `SEARCH_ANSWER_API_KEY`
- `SEARCH_ANSWER_API_BASE`
- `EVALUATOR_API_KEY`
- `EVALUATOR_API_BASE`
- embedding key / base / model 配置

## 需要准备的 `.env`

在 repo 根目录创建 `.env`，最少填：

```bash
SEARCH_ANSWER_API_KEY=...
SEARCH_ANSWER_API_BASE=...
SEARCH_MODEL=gpt-4o-mini
ANSWER_MODEL=gpt-4o-mini

EVALUATOR_API_KEY=...
EVALUATOR_API_BASE=...
EVALUATOR_MODEL=Qwen/Qwen3-14B

OPENAI_EMBEDDING_API_KEY=...
OPENAI_EMBEDDING_API_BASE=...
OPENAI_EMBEDDING_MODEL=text-embedding-v4
OPENAI_EMBEDDING_DIMENSIONS=1024
```

`gpt-4o-mini` 写入会复用 `SEARCH_ANSWER_*` endpoint，所以 `ADD_API_*` 可以不填。若要用其他 Add 模型，再补 `ADD_API_KEY/ADD_API_BASE/ADD_MODELS`。

## 重开 Codex 后的推荐启动命令

推荐只给当前 repo 写权限，但不开 approval、允许网络：

```bash
cd /Users/anitaleungxx/Desktop/story_add
codex --sandbox workspace-write --approval-policy never --network enabled
```

如果你的 Codex 版本参数名不同，可以用同义配置：

```bash
codex --dangerously-bypass-approvals-and-sandbox
```

第二个是完全放开，风险更高；更推荐第一个。

## 重开后给 Codex 的接续提示词

```text
继续上次 story_add 的写入消融评测。先读 NEXT_STEPS.md、写入消融方案.md 和 scripts/run_write_ablation.py。当前目标是只改写入侧，使用 gpt-4o-mini 写入、dense retrieval、下游全部 default。先跑 smoke test，再跑完整六方案 + baseline 矩阵，最后汇总 outputs/write_ablation_dense/summary.json，分析哪个写入形式/bucket 设计最好。
```

## 下一步命令

### 1. Smoke test

```bash
python3 scripts/run_write_ablation.py \
  --env .env \
  --include-baseline \
  --jobs locomo_conv1 \
  --modes memory_only \
  --max-units 2 \
  --max-questions 5
```

### 2. 完整矩阵

```bash
python3 scripts/run_write_ablation.py \
  --env .env \
  --include-baseline \
  --jobs locomo_conv1,locomo_conv2,halumem_user0,halumem_user1 \
  --modes memory_only,mem_session,session_via_mem
```

## 结果位置

- 总汇总：`outputs/write_ablation_dense/summary.json`
- 方案 prompt：`outputs/write_ablation_dense/_prompt_variants/`
- 每组评测明细：`outputs/write_ablation_dense/<scheme>/<job>/<mode>/...`

## 分析重点

优先比较：

- LoCoMo `memory_only`：短事实、列表题、When 题是否提升
- LoCoMo `mem_session`：是否稳定，不因错误 memory 定位拖累 session
- HaluMem `memory_only`：否定前提、关系缺失、当前状态是否提升
- 成本指标：memory parent/child 数、Add 错误率、运行时间

不要只看总准确率；需要按 raw 对/memory 错、raw 错/memory 对的样例复盘。
