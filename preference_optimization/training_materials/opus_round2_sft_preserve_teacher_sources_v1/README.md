# Opus Round2 SFT: preserved teacher sources

这是一套从 Claude Opus Round2 writer 轨迹整理出的 chat-SFT 材料。它面向“模型负责生成记忆事实，代码负责管理 memory store”的训练与部署方式。数据保留 Opus 原始写入的全部事实和 source provenance，没有删除只引用历史证据的事实，也没有从 UPDATE 型事实中移除历史 `source_ids`。

## 1. 应该选哪个版本

两个目录使用相同 conversation split、相同输入和相同 teacher facts，区别只有 target 字段：

| 版本 | 模型输出字段 | 删除字段 | 建议用途 |
| --- | --- | --- | --- |
| `no_ksv` | `bucket_type, subject_key, predicate_key, text, source_ids` | `kind, status, validity` | **默认训练版本；即“砍掉 K/S/V 三个字段”** |
| `no_vk_keep_status` | 上述字段加 `status` | `kind, validity` | 单独验证 status 是否有价值的消融 |

不要把两个版本直接混在一次 SFT 中：同一输入对应两个不同输出 schema，会给模型制造冲突。如果要比较 status，使用同一 base model、seed、sampler、sequence policy 和优化参数分别训练。

删除 K/S/V 不等于删除事实信息：

- `bucket_type` 已表示记忆的功能类型，因此不再要求 `kind`。
- `status` 在 `no_ksv` 中不作为结构字段；reported、planned、hypothetical 等重要语义必须直接写入 `text`。
- `validity` 会随时间变化，不作为 writer target；运行时可根据当前事实、更新关系和时间字段派生。

## 2. 数据规模与目录

每个版本都有 1,995 个 session、28,390 条事实，其中 train 1,770 行、validation 225 行。split 按完整 trajectory 划分，同一 conversation 的 turn 不会跨 train/validation。

| 数据源 | session | fact |
| --- | ---: | ---: |
| 小说 `novel_round2_516` | 516 | 5,127 |
| LoCoMo `locomo_round2_conv3_10` | 234 | 3,128 |
| HaluMem `halumem_round2_user2_19` | 1,245 | 20,135 |

每个 variant 目录包含：

- `train.jsonl` / `validation.jsonl`：可直接交给 chat-SFT loader 的数据。
- `prompt.txt`：该 variant 的完整 system prompt。
- `target_schema.json`：assistant JSON 的严格 schema。
- `manifest.json`：计数、长度分布、teacher 和 provenance 审计结果。
- `samples.jsonl`：每个数据源的少量完整样例。
- `raw_conversations/`：只用于审计的原始 conversation；**不要把整个原始文件直接喂给模型**。
- `retrieval_reference/`：writer-history dense retrieval 的算法说明、代码快照和输入序列化示例。

## 3. 一行训练数据是什么

每行都是：

```json
{
  "id": "trajectory:turn",
  "messages": [
    {"role": "system", "content": "完整 Round2 prompt"},
    {"role": "user", "content": "序列化后的 writer 输入 JSON"},
    {"role": "assistant", "content": "{\"facts\":[...]}"}
  ],
  "metadata": {"dataset_id": "...", "trajectory_id": "...", "split": "train"}
}
```

`messages[1].content` 是 JSON 字符串，包含：

- `dataset_context`：数据集和 speaker 语义，小说会明确 speakerA 是玩家侧输入、speakerB 是叙事引擎。
- `speaker_semantics`：speaker 的显式映射。
- `history_turns`：最多两个最近原文 session，只用于指代消解。
- `current_turn`：当前要写入的原文 session。
- `retrieved_memory_by_bucket`：从累计历史 memory 中 dense retrieve 的相关 parent，不是全部历史记忆。

`messages[2].content` 是训练 target。默认 `no_ksv` 示例：

```json
{"facts":[{"bucket_type":"profile","subject_key":"paz","predicate_key":"identity.occupation","text":"Paz is a war correspondent.","source_ids":["trace:T0001:B1"]}]}
```

Key contract：

- `subject_key` 是单层 canonical entity/topic key，不能包含 `.`。
- `predicate_key` 固定为两层 `domain.slot`。
- parent identity 是 `(bucket_type, subject_key)`。
- child identity 是 parent 内的 `predicate_key`。

## 4. SFT 代码必须怎么处理

1. JSONL loader 直接读取 `messages`，不要把 user/assistant JSON 反复反序列化后改写。
2. 使用 base model 的原生 chat template；Qwen 使用 non-thinking 模式（支持时传 `enable_thinking=False`）。
3. system 和 user token 全部 mask，只在 assistant response 上计算 loss，即 `train_on_inputs=false`。
4. assistant 结尾只添加一个 EOS；padding token 必须 mask，不要额外添加第二个 answer prefix。
5. 原样使用 trajectory-level train/validation split。
6. 训练前用当前 variant 的 `target_schema.json` 校验 assistant JSON；`{"facts":[]}` 是合法输出。
7. 不要截断 `current_turn` 或 assistant target。长度超限时，依次删除最低分 retrieved memory、最旧 history session，仍超限则丢弃并记录该行。
8. `manifest.json` 的长度单位是字符而不是 token。输入最长约 144k 字符，必须用实际 tokenizer 重新测量。

典型 labels 构造：

```python
prompt_ids = tokenizer.apply_chat_template(
    row["messages"][:2],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
)
full_ids = tokenizer.apply_chat_template(
    row["messages"],
    tokenize=True,
    add_generation_prompt=False,
    enable_thinking=False,
)
assert full_ids[:len(prompt_ids)] == prompt_ids
labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
```

如果 tokenizer 版本不接受 `enable_thinking`，只有在确认渲染后的模板不会插入 thinking block 后才能移除该参数。

## 5. 训练后怎么跑一次写入

线上每个 conversation 必须按 session 顺序推进；不同 conversation 可以并行。每个 session 的流程如下：

1. 用当前 session 全文检索累计 memory store，得到 `retrieved_memory_by_bucket`。
2. 取最多两个最近原文 session 作为 `history_turns`。
3. 按训练数据完全相同的 JSON shape 组装 user content，并使用对应目录的 `prompt.txt` 作为 system message。
4. 以 non-thinking、temperature 0 调用微调模型，要求输出一个完整 `{"facts":[...]}` JSON。
5. 解析并用 `target_schema.json` 校验；截断、非 JSON 或未知字段都不能写入 store。
6. 对每条 fact 校验 bucket、key 和 source；随后由本地代码执行 upsert、UUID、时间和图结构处理。
7. 每个成功 session 后保存 checkpoint，再进入下一 session。

模型**不负责**输出：

- ADD / UPDATE action；
- parent / child UUID；
- parent-child wrapper；
- retrieval score；
- `anchor_time` / `resolved_time`；
- `kind` / `status` / `validity`（默认 `no_ksv`）。

运行时必须按全局 store 做确定性 upsert，不能把“是否检索到旧 parent”当作是否 UPDATE 的依据：

```text
parent = store.find(bucket_type, subject_key)
if parent does not exist:
    create parent

child = parent.find(predicate_key)
if child exists:
    update child text and merge source_ids
else:
    append child
```

Dense retrieval 只负责给 writer 提供语义上下文。如果 retrieval 漏掉旧 parent，store 层仍必须通过 exact key 找到旧 child；否则相同 `predicate_key` 会被重复追加。

## 6. Writer-history retrieval

`retrieved_memory_by_bucket` 的历史生成规则为：

1. 当前 session 的非空消息文本用换行连接成 query。
2. 每个历史 parent 表示为 `bucket_type: subject_key` 加全部 child text。
3. 对 query 和 parent 表示做 embedding/cosine similarity。
4. 保留 score >= `0.6` 的候选。
5. 每个 bucket 独立排序并保留 Top-5 parent。

历史实验使用的 embedding model 名称没有写进候选 archive，因此无法仅从训练文件证明具体模型；已经生成的 candidate membership、顺序和 score 均保留。完整约定见 `retrieval_reference/README.md`。

## 7. Preserved-source 版本的限制

该版本刻意保留 teacher provenance，因此：

- 没有删除 437 条缺少 current-turn source ID 的事实。
- 没有移除 UPDATE 型输出中的 511 个历史 source-ID occurrence。
- 共保留 43,979 个 source-ID occurrence。
- 其中 4 个小说 source ID 因 Opus 拼错 trajectory UUID，无法在可见输入中解析；具体记录见 manifest。

因此训练 loader 不应因为这 4 个 teacher typo 直接拒绝整个数据集，可在 preflight 中记录它们。部署时仍应验证新生成的 source ID 是否来自当前/history/retrieved 可见输入，并将未知 ID 拒绝或记录为错误。

这套数据是 Opus teacher distillation，不是人工 gold；仍可能包含过写、冗余、实体别名和少量错误归因。建议先作为 SFT 初始轨迹，再用 QA、规则审计和 preference filtering 做第二阶段筛选。

## 8. 审计与重建

快速检查统计：

```bash
jq '.stats | {records, facts, by_dataset, unresolvable_source_id_occurrences}' \
  preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/manifest.json
```

如果仓库同时具备原始 preference archives、`round2_key_clean_v1` 后处理产物和构建脚本，可确定性重建：

```bash
python3 scripts/build_opus_round2_sft_preserve_teacher_sources.py --force
```

重建会覆盖该输出目录；只有在源 archive 完整且确实要重新导出时才运行。
