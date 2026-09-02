# 写入探索与 SFT 数据构建方法

这份文档回答三个问题：消融到底改变了什么、模型和代码各自负责什么、最后的 SFT 数据从哪里来。

## 1. 消融实验的共同控制变量

写入侧实验的目标是判断“memory 应该怎样写”，不是同时改变整条 QA 链路。因此每个写入方案都尽量固定：

- Add writer 默认使用 `gpt-4o-mini`；
- 下游 Search / Answer / Eval 使用同一套默认配置；
- 主要比较使用 dense retrieval，`top-k=30`；
- 同一批 job、同一份输入数据、同一组 QA 题；
- 只替换 Add prompt、bucket 类型或 writer 输出协议；
- 每个方案都保存 prompt variant、manifest、checkpoint、score summary，不能用 partial/invalid 产物补齐其他方案。

评测模式分别回答不同问题：`memory_only` 测试结构化 memory 自己能否回答，`mem_session` 测试 memory 定位后再看原文是否更稳，`session_via_mem` 测试只用 memory 做 session 定位的代价。

## 2. 探索过的写入方案

### 2.1 四桶 prompt overlay

这组方案保留原来的 `person/location/event/item` 四桶，只在默认 bucket prompt 后追加实验规则。这样可以隔离“写法改变”而不是“数据库结构改变”。

| 方案 | 实际改变 | 想验证的假设 |
| --- | --- | --- |
| `baseline_4bucket` | 原 prompt 不改 | 控制组 |
| `atomic_cards` | 每条 child 写成一个原子 QA 证据卡，加入 `fact_type/subject/attribute/value/time` 检索标签 | 短事实不再被摘要过滤 |
| `timeline_state` | 强制记录状态变化、旧值/新值、as-of 时间和相对时间解析 | When / 当前状态题受益 |
| `negation_lists` | 明确保存 `negative_fact`，列表按成员保存并做 union | 否定前提、列表完整性提升 |
| `evidence_dense` | child 文本保留题目可能复用的主语、动词、宾语、日期、地点和原词 | dense 召回更容易命中 |
| `qa_capability_4bucket` | 仍是四桶，但把四桶重新定义为 QA 能力 lane | 不改 bucket 数量也能提升覆盖 |
| `capability_6bucket` | 改为 `profile/timeline/preference/relationship/evidence/list` 六个能力桶 | 直接按问题能力路由是否优于实体类型路由 |

每个四桶方案都由 `scripts/run_write_ablation.py` 生成独立 prompt 目录，然后顺序执行 Add、Search、Answer、Eval。模型仍然输出 parent/child 风格 JSON；本地 runner 负责把返回内容写入 store。

### 2.2 Round2 coordinated writer

前面的四桶实验说明仅改 tag 或 bucket 名不够，后续改成一次 session 一个 coordinated writer，代码中对应 `refine_v1_owner_state` 和 `refine_v2_coverage_chain`。

每个 session 的 writer 输入是：

1. 当前 session 的全部消息；
2. 最近最多两个原文 session，用来解析代词和引用；
3. 当前累计 memory store 的 dense 历史检索结果：相似度阈值 `0.6`，每个 bucket Top-5 parent；
4. 数据集和 speaker 语义，尤其互动小说中 `speakerA` 是玩家输入、`speakerB` 是叙事引擎，不能把叙事引擎误当角色；
5. 对应的六桶 Round2 prompt。

`refine_v1` 重点是六个 bucket 的 exclusive owner 和状态语义；`refine_v2` 再加一遍逐句 coverage pass，要求保留所有会区分 QA 答案的命题，包括具体动作、数字、日期、否定、旧值/新值、因果两侧 premises、attempt 的确切结果和历史版本。它不再给模型设置很小的 facts 上限，也不把一个长 session 压成几个主题摘要。

## 3. 模型负责什么

模型负责语义判断和文本表达，不负责数据库操作：

- 从 `current_turn` 抽取当前消息直接支持的事实；
- 判断事实的 owner bucket；
- 将事实拆成一个 proposition 一个 child，保留主语、关系、对象、日期、地点、数字、否定和不确定性；
- 选择稳定的 `subject_key` / `predicate_key`，并复用检索到的 canonical key；
- 识别 `profile/current_state/transition/event/plan/attempt/list/relationship/preference/evidence` 等事实类型；
- 对说话人观点保留 `reported/asserted/planned/hypothetical` 等语义，不把建议、计划或尝试误写成已完成事实；
- 给每条事实填入能够支撑它的当前消息 `source_ids`；
- 在原始 Round2 candidate 中，模型还会输出 `kind/status/validity`，用于分析字段价值和后处理。

Round2 的模型目标是 flat facts，而不是 graph operation。例如：

```json
{
  "facts": [
    {
      "bucket_type": "timeline",
      "bucket_key": "john",
      "fact_key": "career.job_change",
      "kind": "event",
      "status": "asserted",
      "validity": "historical",
      "text": "On 20 January 2023, Jon lost his job as a banker.",
      "source_ids": ["D3:2"]
    }
  ]
}
```

模型不应该生成 runtime UUID、ADD/UPDATE 决策、parent-child wrapper、embedding score、`anchor_time` 或 `resolved_time`。这些字段依赖完整 store 和代码规则，不能让模型自行猜。

## 4. 后续代码负责什么

### 4.1 写入运行时

代码负责确定性和可恢复性：

1. 组装 prompt、发送请求、解析 JSON；空响应或 JSON 损坏按协议重试，截断 JSON 不当作成功。
2. 校验 bucket、字段、source ID 和文本；拒绝不合法事实，保留 session error。
3. 依据 `(bucket_type, subject_key, predicate_key)` 查询完整 store，决定是 ADD 还是 UPDATE；dense retrieval 只给模型上下文，不能承担数据库去重。
4. 分配 parent/child UUID，创建 parent-child graph，合并旧 `source_ids`，计算 `anchor_time/resolved_time`，并在每个 session 后写 checkpoint。
5. 对同一 canonical child 做 exact-key upsert，避免把同一事实的近义改写堆成多个竞争 Top-K 的 child。
6. 对最终 store 建 embedding/index；QA 阶段再执行 dense/sparse Search、Answer 和 Eval。

### 4.2 SFT 导出阶段

SFT builder 还会做一层与线上落库不同的教学数据清理：

- 把运行时 memory 的 parent/child UUID、action、score 和嵌套 graph 从输入中移除；
- 将检索 memory 清理成 `bucket_type/subject_key/predicate_key/text/source_ids`；
- 只保留必要的 `history_turns` 和当前 session，不把所有历史 store 倾倒给模型；
- 删除 `questions`、gold answer、`memory_points` 等评测标注，防止 writer 看到答案；
- 用 strict `target_schema.json` 校验 assistant target；
- 训练 loss 只落在 `messages[2]` 的 assistant JSON，输入和 system prompt 不计算 loss；
- 按完整 trajectory 切 train/validation，不能把同一对话的相邻 session 随机拆到两边；
- 不截断 current turn 或 assistant JSON target；Qwen 运行时显式关闭 thinking。

## 5. 最后 SFT 数据是怎样构建的

### 5.1 原始 candidate archive

先把已完成的 Round2 writer 运行产物整理成中性 candidate archive，而不是直接把某个模型的输出称为金标：

| 数据集 | trajectory | sessions | 每个 writer 的候选 |
| --- | ---: | ---: | ---: |
| 互动小说 `novel_round2_516` | 21 | 516 | GPT-4o-mini + Claude Opus |
| LoCoMo `locomo_round2_conv3_10` | 8 | 234 | GPT-4o-mini + Claude Opus |
| HaluMem `halumem_round2_user2_19` | 18 | 1,245 | GPT-4o-mini + Claude Opus |

每条 record 保留原 conversation/session、两个 writer candidate、writer 输入中的 history/retrieved memory、prompt 和 provenance。三个 manifest 的 validation errors 都是 0；问题集不进入 writer input。

### 5.2 key-clean 中间层

`scripts/postprocess_round2_keys.py` 将原始模型字段变成稳定的 clean fact：

- `bucket_type` 归一化到六桶；
- `subject_key` 变成单层 canonical subject，不允许 `.`；
- `predicate_key` 归一化为恰好两层 `domain.slot`；
- 保留 `source_fact` 保存原始 `bucket_key/fact_key/kind/status/validity` 供审计；
- 保留原始 text 和 source IDs，不把 heuristic key normalization 当成事实改写；
- 为每条 clean fact 生成稳定 clean ID，便于对齐、审计和后续 DPO。

### 5.3 teacher 和 target 选择

当前 SFT 是从 **Claude Opus Round2 candidate** 做 teacher distillation，不是人工 gold，也不是“Opus 自动等于 preferred”。选择它的原因是候选覆盖和事实粒度更高；GPT-4o-mini candidate 仍保留在同一 archive 中，后续可用于 preference 对或对照训练。

随后由 `scripts/build_opus_round2_sft_materials.py` 生成两种字段消融：

- `no_ksv`：只保留 `bucket_type, subject_key, predicate_key, text, source_ids`，去掉 `kind/status/validity`；
- `no_vk_keep_status`：去掉 `kind/validity`，保留 `status`，用于单独测 status 是否有价值。

当前推荐的完整归档是 `preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/`。它保留所有 28,390 条 Opus clean facts 和所有 teacher source IDs，包含 1,995 sessions、1,770 train rows、225 validation rows；`no_ksv` 是默认训练入口。

另有一个 current-only 版本，会丢掉没有当前 turn source ID 的事实并删除历史 source ID。它适合严格线上 contract，但不适合做 lossless teacher distillation。preserve-teacher 版本因此额外保留了 437 条历史事实和 511 个历史 source-ID occurrences；其中 4 个 Opus 生成的 novel UUID 无法解析，已在 manifest 中作为审计异常保留，不能把它们误当成数据完全干净。

### 5.4 这批 SFT 数据的定位

这批数据是“带真实 writer 输入上下文的高覆盖 teacher 轨迹”，适合先做 SFT、字段消融和检索/写入行为研究；它不是最终金标。后续如果要做 DPO 或发布模型，应再加入人工/独立 judge 质量标注，重点过滤：实体 alias 漂移、过度泛化、错误 current 状态、重复事实、未被当前证据支持的推断，以及 source ID 错误。

## 6. 对接手人的最短判断

- 线上运行时：模型提取事实，代码决定如何落库。
- SFT 训练时：模型学习 flat fact 抽取和 bucket/key/text/source 的写法，代码仍负责运行时 upsert、ID、时间、source 合并和索引。
- 训练 target 的基础不是 QA gold，而是经过 schema 校验、key clean 和 provenance 处理的 Opus Round2 teacher candidate；因此训练前必须保留其“teacher、未标注、可审计”的定位。
