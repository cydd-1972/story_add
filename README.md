# Story Add — Memory Writer Benchmark and SFT Data

对话/小说长上下文记忆系统：仓库保留早期 **person / location / event / item** 四桶 benchmark，也包含 Round2 六桶 writer、写入形态消融和 Opus teacher SFT 数据。记忆写入后可通过多种检索模式做问答与评分。

核心流程：

```text
数据适配 → Add（写桶）→ Search（dense 向量 / sparse BM25）→ Answer → LLM Eval
```

## 目录结构

交接入口：先读 [`AGENTS.md`](AGENTS.md) 和 [`docs/给接手人的说明.md`](docs/给接手人的说明.md)，目录边界见 [`docs/PROJECT_LAYOUT.md`](docs/PROJECT_LAYOUT.md)。

如果只是要开始处理当前主线，按这个顺序即可：

1. 实验启动只看 [`docs/三条实验启动命令.md`](docs/三条实验启动命令.md)：Add-only、全程测评、已有 Add 后直接测评。
2. `python3 scripts/verify_handoff.py`
3. 看 `outputs/final_writer_answer_summary.html`
4. 训练从 `preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/` 开始
5. 需要真实 API 时，先跑一个 LoCoMo 单 session smoke，不要先跑全量

| 路径 | 作用 |
|------|------|
| `memory_system/` | 核心库：适配器、写入、检索、评测 runner |
| `memory_cli.py` | 命令行入口（`apply` / `benchmark`） |
| `scripts/` | 常用实验脚本（LoCoMo / HaluMem / Story / BM25） |
| `prompts/` | 四桶写入 prompt；`prompts/story/` 为小说专用 |
| `test_data/` | 评测数据（LoCoMo、HaluMem、story_qa） |
| `web/locomo_viewer/` | LoCoMo 结果简易可视化 |
| `AGENTS.md` | 给下一个 agent / 工作人的接手规则和禁区 |
| `.env` | 本地 API 配置；不进入 Git，变量名见本 README 和进展报告 |
| `outputs/` | 本地实验结果（已 gitignore，不上传） |
| `preference_optimization/` | Round2 writer candidate、后处理与 SFT 训练材料 |
| `docs/` | 交接说明、实验口径和项目结构 |

根目录的 `前序测评结果.md`、`写入消融方案.md`、`写入消融日报.md` 是历史记录，方便追溯但不是当前结论。当前结论以 `docs/给接手人的说明.md` 和 `outputs/experiment_matrix_registry.md` 为准。

### `memory_system/` 模块

| 文件 | 作用 |
|------|------|
| `benchmark_runner.py` | Add / Search / Answer / Eval 主流程 |
| `source_adapters.py` | LoCoMo / HaluMem / Story / Novel 数据适配 |
| `store.py` / `models.py` | 记忆存储与数据结构（parent–child + `source_ids`） |
| `writers.py` / `prompts.py` | 四桶 Writer 与 prompt 拼装 |
| `semantic.py` | Embedding 检索 |
| `sparse.py` | BM25 sparse 检索 |
| `v6_prompts.py` | Search / Answer / Eval 提示词 |
| `env_config.py` | 从 `.env` 读取模型与检索配置 |
| `llm_client.py` | OpenAI 兼容 Chat API 客户端 |
| `metrics.py` | F1 / BLEU |
| `time_utils.py` | 相对时间解析 |
| `adapter.py` | 小说 `.readable.json` 加载 |

### `scripts/` 脚本

| 脚本 | 作用 |
|------|------|
| `run_single_conversation.py` | 跑单个 LoCoMo conversation（Add+QA） |
| `rerun_qa_from_snapshot.py` | 复用已有 `add_snapshot` 只重跑 QA |
| `run_halumem.py` | HaluMem 四模式评测 |
| `run_story_smoke.py` | 小说 Story QA 四模式 |
| `run_bm25_eval.py` | 基于已有 Add 快照重跑 dense/sparse 四模式 |
| `run_locomo_4omini_add.py` | 用 gpt-4o-mini 只做写入（可改数据集） |
| `build_eval_products.py` / `build_eval_products_sparse.py` | 汇总评测产物 |
| `build_locomo_viewer_data.py` | 生成 `web/locomo_viewer/data.json` |

## 环境准备

需要 **Python 3.10+**（当前实现主要依赖标准库，无额外 pip 包）。

```bash
cd story_add
touch .env
# 编辑 .env，填入 ADD / Search-Answer / Evaluator / Embedding 的 API Key
```

`.env` 的完整配置分组见 [`docs/进展报告_2026-09-02.md`](docs/进展报告_2026-09-02.md#35-环境变量配置)。常用开关：

| 变量 | 含义 |
|------|------|
| `V6_RETRIEVAL` | `dense` 或 `sparse`（BM25） |
| `V6_SEARCH_TOP_K` | 记忆 top-k（默认 30） |
| `V6_SEARCH_SOURCE_TOP_K` | 原文/session top-k |
| `V6_SEARCH_SOURCE_UNIT` | `utterance` / `session` / `raw_session` |
| `V6_ANSWER_INCLUDE_MEMORY` | Answer 是否带记忆摘要 |
| `V6_*_CONCURRENCY` | Search / Answer / Eval 并发 |

## 四种检索模式

| 模式 | 含义 |
|------|------|
| `raw_session` | 不写桶；直接对 session 检索作答 |
| `memory_only` | 只检索记忆 |
| `mem_session` | 记忆定位 + 扩成 session，记忆与 session 都给 Answer |
| `session_via_mem` | 用记忆定位 session，Answer 只看 session |

## 怎么跑

### 1) 通用 benchmark（CLI）

```bash
python3 memory_cli.py benchmark \
  --data-root test_data \
  --output-dir outputs/benchmark \
  --prompt-dir prompts \
  --max-conversations 1 \
  --max-units 2 \
  --max-questions 5 \
  --datasets locomo_refined.json
```

### 2) LoCoMo 单会话

```bash
python3 scripts/run_single_conversation.py \
  --conversation-index 0 \
  --add-model claude-opus-4-7 \
  --output-dir outputs/locomo_run
```

### 3) HaluMem（前两个 user 示例）

```bash
python3 scripts/run_halumem.py \
  --conversation-index 0 \
  --max-conversations 1 \
  --topk 30 \
  --add-model claude-opus-4-7 \
  --output-root outputs/halumem_user0
```

### 4) 小说 Story QA

```bash
python3 scripts/run_story_smoke.py \
  --output-root outputs/story_full \
  --topk 30 \
  --add-model claude-opus-4-7
```

### 5) 复用 Add 快照做 BM25 四模式

先保证对应 job 的 `add_snapshot` 路径在 `scripts/run_bm25_eval.py` 的 `JOBS` 里配置好，再：

```bash
python3 scripts/run_bm25_eval.py \
  --retrieval sparse \
  --jobs locomo_conv1,locomo_conv2 \
  --output-root outputs/bm25_eval \
  --topk 30
```


### 6) 写入方案消融（gpt-4o-mini Add + dense retrieval）

生成并评测多个写入 prompt / bucket 方案；下游 Search / Answer / Eval 仍走默认配置，只覆盖 dense retrieval 和模式开关。

```bash
python3 scripts/run_write_ablation.py \
  --env .env \
  --include-baseline \
  --jobs locomo_conv1,locomo_conv2,halumem_user0,halumem_user1 \
  --modes memory_only,mem_session,session_via_mem
```

只复现早期七方案中的 **`capability_6bucket`** 对照：

```bash
python3 scripts/run_write_ablation.py \
  --env .env \
  --schemes capability_6bucket \
  --jobs locomo_conv1,locomo_conv2,halumem_user0,halumem_user1 \
  --modes memory_only,mem_session,session_via_mem \
  --downstream-concurrency 4
```

先检查实验矩阵和生成的 prompt：

```bash
python3 scripts/run_write_ablation.py --dry-run --include-baseline
```

结果汇总写入 `outputs/write_ablation_dense/summary.json`；每个方案的实际 prompt 会生成到 `outputs/write_ablation_dense/_prompt_variants/`。

Round2 主线（`refine_v2_coverage_chain`）的历史结果和完整 prompt 不由这个早期消融脚本直接重建；先看 `outputs/write_refinement_dense/` 和 `docs/WRITE_AND_SFT_METHOD.md`，确认 API 配置后再使用对应脚本。

## Round2 no-KSV SFT 与写入

完整训练材料位于：

```text
preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/
```

推荐使用其中的 `no_ksv`。这里“砍掉三个字段”特指不让模型输出：

```text
kind / status / validity
```

仍然保留六桶 `bucket_type`、一级实体 `subject_key`、两层语义 `predicate_key`、事实 `text` 和 provenance `source_ids`。`no_vk_keep_status` 仅用于验证 status 价值，不应和 `no_ksv` 混训。

训练时直接读取 JSONL 的三条 `messages`，使用模型原生 chat template；Qwen 显式关闭 thinking，只在 assistant response 上计算 loss，并原样保留 trajectory-level split。不要把 `raw_conversations/` 整体作为训练输入，也不要截断 `current_turn` 或 assistant JSON target。

训练后的 writer 每个 session 按以下顺序运行：

```text
当前 session
  -> dense retrieve 历史 parent（每桶 Top-5，threshold 0.6）
  -> 加入最近两个原文 session
  -> 用 no_ksv/prompt.txt + 同构 user JSON 调用 non-thinking writer
  -> 校验 {"facts":[...]} against target_schema.json
  -> 代码按 (bucket_type, subject_key, predicate_key) 做 ADD/UPDATE
  -> 代码分配 UUID、合并 source_ids、计算时间并保存 checkpoint
```

模型不输出 ADD/UPDATE、UUID、parent-child wrapper、score 或时间字段。运行时的 exact-key upsert 必须查询完整 store，不能依赖 dense retrieval 是否命中旧 parent；retrieval 只给模型上下文，不能承担数据库去重。

数据 schema、SFT labels、sequence-length policy、writer 输入示例、retrieval 实现和 preserved-source 限制详见 [训练材料说明](preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/README.md) 和 [SFT 数据说明](preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/sft_data.md)。

## 数据说明

| 文件 | 说明 |
|------|------|
| `test_data/locomo_refined.json` | LoCoMo 对话 + QA |
| `test_data/HaluMem-Medium.jsonl` | HaluMem Medium |
| `test_data/story_qa/results/trace*_final.json` | 小说交互 trace + QA |

本地小说原始目录、`outputs/` 下实验产物默认不上传。

## 安全注意
