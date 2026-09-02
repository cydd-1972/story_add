# 训练数据交接

更新时间：2026-08-21

## 1. 训练数据从哪里来

训练数据不是从 QA gold 直接拼出来的，而是从 Round2 writer 的真实运行轨迹构建：每个 session 保存当前 session、最近历史、writer 检索到的 memory、GPT-4o-mini candidate 和 Claude Opus candidate。候选先做 schema 校验，再做 key-clean 和字段清理，最后导出 chat-SFT JSONL。

LoCoMo/HaluMem archive 明确排除了主测试矩阵已经使用的前两条轨迹；小说 archive 是另一批 21 条互动轨迹，不能和 4 条测试 trace 直接视为同一数据切分：

| archive | 来源 | trajectory | sessions | GPT-4o-mini facts | Opus facts |
| --- | --- | ---: | ---: | ---: | ---: |
| `novel_round2_516` | 互动小说 | 21 | 516 | 2,923 | 5,127 |
| `locomo_round2_conv3_10` | LoCoMo conv3-conv10 | 8 | 234 | 1,668 | 3,128 |
| `halumem_round2_user2_19` | HaluMem user2-user19 | 18 | 1,245 | 12,435 | 20,135 |
| **合计** |  | **47** | **1,995** | **17,026** | **28,390** |

三个 candidate archive 的 writer candidate 数量都是每个 session 一份 GPT-4o-mini + 一份 Opus；manifest 的 validation errors 都为 0。

## 2. 最终 SFT 数据规模

当前完整 teacher-preserving SFT 包位于：

`preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/`

直接训练时使用的文件是：

`/Users/anitaleungxx/Desktop/story_add/preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/train.jsonl`

验证集是：

`/Users/anitaleungxx/Desktop/story_add/preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/validation.jsonl`

两种字段 variant 的数量相同：

| 项目 | 数量 |
| --- | ---: |
| session / record | 1,995 |
| train rows | 1,770 |
| validation rows | 225 |
| Opus clean facts | 28,390 |
| source ID occurrences | 43,979 |
| 无法解析的 source ID | 4 |

train/validation 按完整 trajectory 切分，不按单个 session 随机切分，避免同一轨迹泄漏到两边。当前 `no_ksv` 和 `no_vk_keep_status` 的 facts 内容相同，只差是否保留 `status` 字段。

## 3. SFT target 学什么

推荐入口是 `no_ksv/`。assistant target 每条 fact 只包含：

```json
{
  "bucket_type": "timeline",
  "subject_key": "john",
  "predicate_key": "career.job_change",
  "text": "On 20 January 2023, Jon lost his job as a banker.",
  "source_ids": ["D3:2"]
}
```

`no_ksv` 不让模型输出 `kind/status/validity`；`no_vk_keep_status` 保留 `status`，用于测 status 是否有帮助。两种 target 都不包含 parent/child UUID、ADD/UPDATE、score、anchor/resolved time 或 graph wrapper。

模型学习的是：从当前 session 提取原子事实、路由六个 owner bucket、规范主体和 predicate、写自包含文本、保留当前证据 source ID。线上运行时的 ADD/UPDATE、UUID、时间链、source 合并和 embedding/index 仍然由代码负责。

## 4. SFT 构建过程

1. `preference_optimization/datasets/*/records/` 保存中性 writer candidates，不把 writer 身份直接当 preference label。
2. `scripts/postprocess_round2_keys.py` 生成 `postprocessed/round2_key_clean_v1/`：subject 单层化、predicate 规范成 `domain.slot`，原始字段放进 `source_fact` 供审计。
3. `scripts/build_opus_round2_sft_materials.py` 读取 Opus `clean_facts`，只保留有当前 turn source ID 的 facts，清理 retrieved memory 的 runtime ID/action，并排除 `questions`、gold answer、`memory_points`。
4. `scripts/build_opus_round2_sft_preserve_teacher_sources.py` 生成当前推荐的 preserve-teacher 版本：不丢历史 teacher facts，也不剥离历史 source IDs，因此保留全部 28,390 facts。
5. 每条样本写成 `system/user/assistant` 三段 messages；loss 只计算 assistant JSON，使用模型原生 chat template，Qwen 关闭 thinking，不截断当前 turn 或 target。

## 5. 训练数据的边界和风险

- 这是一份 Opus teacher trajectory，不是人工金标，也不是已经完成偏好标注的 DPO 数据。
- `labels/` 目前没有最终 preference labels；如果做 DPO，需要人工或独立 judge 标注 chosen/rejected。
- preserve-teacher 包中有 4 个 Opus 生成的 novel UUID 无法解析，已保留并在 manifest 中列出；训练 loader 不应把 source ID 全部可解析作为硬断言。
- 如果目标是线上严格 provenance，可以使用 current-only field-ablation 包；如果目标是 lossless teacher distillation，使用 preserve-teacher 包。

## 6. 训练产物入口

- candidate archive：[preference_optimization/datasets/](../preference_optimization/datasets/)
- key-clean view：[preference_optimization/postprocessed/round2_key_clean_v1/](../preference_optimization/postprocessed/round2_key_clean_v1/)
- 推荐 SFT：[preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/](../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/)
- status 对照：[preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_vk_keep_status/](../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_vk_keep_status/)
- 数据构建说明：[WRITE_AND_SFT_METHOD.md](WRITE_AND_SFT_METHOD.md)
