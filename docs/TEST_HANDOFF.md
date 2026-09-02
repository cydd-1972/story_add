# 测试集交接

更新时间：2026-08-21

## 1. 测试数据规模

这里要区分“仓库里完整可用的数据”与“当前主矩阵实际跑的数据”。

| 数据集 | 输入文件 | 完整轨迹/会话 | 完整 QA 题数 | 当前主矩阵使用 |
| --- | --- | ---: | ---: | ---: |
| LoCoMo | `test_data/locomo_refined.json` | 10 conversations | 1,382 | conv1 + conv2，共 210 题 |
| HaluMem | `test_data/HaluMem-Medium.jsonl` | 20 users | 3,467 | user0 + user1，共 352 题 |
| 互动小说 | `trace_qa_new/trace*_final.json` | 4 traces | 177 | trace1/3/5/6，共 177 题 |
| **合计** |  | **34 条轨迹** | **5,026 题** | **739 题** |

主矩阵的 739 题明细是：LoCoMo `138 + 72`、HaluMem `164 + 188`、小说 `21 + 38 + 33 + 85`。历史 689 题汇总使用旧小说协议，只包含 127 道小说题，因此不能和 739 题直接混排。

## 2. 测试目标和固定口径

测试只比较 Add 写入形态、writer 模型、Answer 模型和 retrieval 行为；同一组对照中保持数据、题目、dense embedding、Top-K 和 evaluator 一致。

主要模式：

- `memory_only`：只把检索出的 memory 给 Answer，测 memory 本身的可用性；
- `mem_session`：memory 定位后扩展到原文 session，memory 和 session 一起回答；
- `session_via_mem`：用 memory 定位 session，但 Answer 不直接看 memory；
- `raw_session`：不写 memory 的原文基线，只用于上限参考。

指标主要是 evaluator 产生的 LLM accuracy，同时保留 F1、BLEU、Unknown 数量、Add 错误数、parent/child 数量和耗时。单次结果用于方向判断，不能当作多 seed 显著性结论。

## 3. 当前有效主结果

统一 dense `memory_only`，689 题历史主矩阵如下；Raw 不是 writer 条件：

| 写入条件 | 4o Answer | Opus Answer | 覆盖 |
| --- | ---: | ---: | --- |
| Raw session | — | 572/689 = 83.02% | 8/8 |
| 原六桶 + 4o writer | 456/689 = 66.18% | 513/689 = 74.46% | 8/8 |
| Round2 + 4o writer | 488/689 = 70.83% | 547/689 = 79.39% | 8/8 |
| Round2 + Opus writer | 514/689 = 74.60% | **576/689 = 83.60%** | 8/8 |

独立的 Compact Canonical Round3 使用完整 739 题、GPT-4o writer + GPT-4o Answer，整体 71.45%；LoCoMo 56.19%、HaluMem 77.56%、互动小说 77.40%。这是另一套题集/协议，不能填回 689 题表格。

字段消融只完成 6 jobs / 621 题：

- 4o Round2 key-clean：71.50% -> 70.21%，下降 1.29 个百分点；
- 4o Round2 no-KSV：72.62%，只可作为局部消融结果。

## 4. 测试产物入口

- 主矩阵口径：[outputs/experiment_matrix_registry.md](../outputs/experiment_matrix_registry.md)
- 汇总表：[outputs/final_writer_answer_summary.md](../outputs/final_writer_answer_summary.md)
- 完整 739 题 Round3：[outputs/gpt4o_compact_canonical_round3_full/](../outputs/gpt4o_compact_canonical_round3_full/)
- Round2 4o writer：[outputs/write_refinement_dense/round2_flat_coverage_chain/](../outputs/write_refinement_dense/round2_flat_coverage_chain/)
- Round2 Opus Answer：[outputs/opus_answer_snapshot_round2/](../outputs/opus_answer_snapshot_round2/)
- key-clean/no-KSV：[outputs/gpt4o_round2_key_clean_ablation/](../outputs/gpt4o_round2_key_clean_ablation/)、[outputs/gpt4o_round2_no_kvs_ablation/](../outputs/gpt4o_round2_no_kvs_ablation/)

实验注册表中标记为 invalid/partial 的目录不能用来补齐主矩阵，尤其是 `outputs/opus_writer_2x2/full_capability/` 和 `full_round2/`。

## 5. 接续测试

有 API 配置后先做一题 smoke，再跑固定主线：

```bash
cd /Users/anitaleungxx/Desktop/story_add
python3 scripts/run_write_ablation.py \
  --env .env \
  --include-baseline \
  --jobs locomo_conv1 \
  --modes memory_only \
  --max-units 2 \
  --max-questions 5
```

完整复核优先覆盖 `locomo_conv1,locomo_conv2,halumem_user0,halumem_user1,story_trace1,story_trace3,story_trace5,story_trace6`，不要把旧 689 题和新 739 题的结果混在一张表里。
