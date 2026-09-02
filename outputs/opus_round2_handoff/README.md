# Opus Round 2 写入交付包

打开 `index.html` 先看方法、节点关系、真实样例、分数和已知缺陷。

## 目录

- `prompts/round2_writer_prompt.txt`：实际使用的 Round 2 writer prompt。
- `data/writer_records/<job>.jsonl`：最完整的写入轨迹；每行对应一个 session，包含输入 prompt、Opus 原始响应、解析后的 `facts`、耗时和错误。
- `data/canonical_memory_view/<job>.jsonl`：便于阅读的最终记忆视图，按 `bucket_type + bucket_key + fact_key` 合并；运行时随机 UUID 被替换成稳定复合 key。
- `data/add_stats/<job>.jsonl`：逐 session 的写入数量、累计 parent/child 数、错误和耗时。
- `data/qa/gpt4o_mini_answer/<job>/`：Opus Round 2 写入后，GPT-4o-mini 回答的逐题结果、检索 evidence 和分数。
- `data/qa/opus_answer/<job>/`：同一写入方案下，Opus 回答的逐题结果、检索 evidence 和分数。
- `data/qa_scores.json`：两种 Answer 模型的 job 级分数。
- `samples/representative_memories.json`：按数据集与 bucket 抽取的快速样例。
- `manifest.json`：数据量、bucket 分布、job 完整性和口径说明。

## JSONL 字段

`writer_records` 中最重要的字段：

- `prompt`：模型看到的完整输入，包括 history、current turn 和检索到的旧记忆。
- `raw_response`：Opus 原样输出。
- `facts`：从响应解析出的 flat facts。
- `unit_id`：当前 session 标识。
- `parse_error` / `api_error` / `pipeline_errors`：三层错误记录。

`canonical_memory_view` 中最重要的字段：

- `parent_key`：`bucket_type::bucket_key`，表示 parent node。
- `memory_key`：`bucket_type::bucket_key::fact_key`，表示 child node。
- `text`：真正参与 dense embedding 和检索的自然语言记忆。
- `source_ids`：支撑这条记忆的原文消息。
- `kind` / `status` / `validity`：事实类型、认识状态和时态有效性。

## 口径提醒

模型只输出 flat facts，不直接输出 parent/child UUID，也不直接决定最终 `ADD`/`UPDATE`。本地代码先根据 `kind` 校正 bucket，再以 `bucket_key` 聚合 parent、以 `fact_key` 匹配 child，最后由 store 执行操作。

`canonical_memory_view` 是交付时从 writer 输出重建的稳定视图，适合阅读和训练数据处理；正式运行时的 parent/child UUID 是随机生成的，因此没有复制进该视图。逐题 QA 的 `evidence_catalog.jsonl` 保留了运行时真实 child UUID。

本交付包不包含 `.env`、API key 或其他凭据。
