# outputs 目录人话说明

`outputs/` 不是一个要全部交接的“成品目录”，而是所有实验运行时的工作台。里面同时有：测试结果、训练数据生成过程、试跑、失败重跑和网页汇总。目录名是内部实验名，不代表最终模型或正式版本。

截至 2026-08-21，已将截图中明确的 smoke/dry-run 以及本页标注为“可不要”的早期 raw run 移入 macOS 废纸篓；下面的说明保留用于解释历史来源和剩余目录。

## 截图中这些目录分别是什么

| 目录 | 人话解释 | 现在的处理建议 |
| --- | --- | --- |
| `write_ablation_dense/` | 第一轮“写入方式对比”：用 GPT-4o-mini 写 memory，比较原四桶、原子事实、时间线、否定/列表、dense 关键词、四桶能力化、六桶能力化等写法。里面是每种写法在测试集上的完整运行文件。 | 只看 `summary.json` 和分析页面即可；原始 job 文件很大，属于历史探索。 |
| `write_refinement_dense/` | 第二轮“把写入方案做得更好”：从六桶能力化继续迭代到 coordinated writer，再到最终的 Round2 coverage chain。 | 真正值得保留的是 `round2_flat_coverage_chain/`；`round0`、`round1` 和 smoke 是路线试验。 |
| `opus_writer_2x2/full_capability/` | 用 Claude Opus 作为写入模型，测试六桶能力化方案；运行中遇到额度错误，只有部分结果。 | 失败/partial，不计分，可以不要。 |
| `opus_writer_2x2/full_round2/` | 用 Claude Opus 作为写入模型，测试最终 Round2 方案；同样因为额度错误没有完整跑完。 | 失败/partial，不计分，可以不要。 |
| `sft_round2_516_gpt4omini/` | GPT-4o-mini 在 21 条互动小说轨迹、516 个 session 上的原始写入过程；每个 session 都有模型输入、原始输出和落库结果。 | 已经生成 candidate archive 后，它只是“原始录像”，不再是唯一数据源。 |
| `sft_round2_516_claude_opus/` | Claude Opus 在同一批 516 个互动小说 session 上的原始写入过程。 | 同上；需要重建 archive 或追查某条原始输出时才保留。 |
| `sft_novel_round2/` | 更早的一版互动小说 Round2 运行，只覆盖 12 条轨迹、291 个 session。 | 被后来的 21 条轨迹/516 session 版本替代，通常可以不要。 |
| `sft_novel_round2_claude_opus/` | 上一条的 Claude Opus 版本，同样是早期 12 条轨迹。 | 被新版 archive 替代，通常可以不要。 |
| `preference_round2_remaining/` | LoCoMo conv3-conv10 和 HaluMem user2-user19 的原始 writer 运行，目的是补齐训练 candidate archive；共 2,958 个 session 运行（两种 writer 各一份）。 | `preference_optimization/datasets/` 已验证后可以不要；否则它是重建 archive 的原始来源。 |

## 用一个流程图理解

```text
测试输入 / 训练对话
        |
        v
writer 原始运行（outputs/sft_*、preference_round2_remaining）
        |
        v
candidate archive（preference_optimization/datasets）
        |
        v
key-clean / SFT 导出（preference_optimization/postprocessed、training_materials）
```

所以：`outputs/sft_*` 是“生成训练数据时的原始过程”，真正交接给训练使用的是 `preference_optimization/` 下的 archive 和 SFT 包。

## 你只需要记住的目录

如果只是接手项目，不需要理解所有历史实验，优先看：

1. `outputs/experiment_matrix_registry.md`：哪些测试结果有效；
2. `outputs/final_writer_answer_summary.md`：测试结果总表；
3. `outputs/write_refinement_dense/round2_flat_coverage_chain/`：当前 Round2 4o writer 主结果；
4. `preference_optimization/datasets/`：训练 candidate archive；
5. `preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/`：推荐 SFT 数据。

其余大多数目录都属于历史对比、原始运行录像或试错过程，不是新的模型、不是新的数据集，也不是必须全部带走的成品。
