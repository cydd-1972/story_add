# 接手工作规则

本文件夹是一个“对话写入记忆后再回答问题”的实验项目。接手时不要先重跑全部实验，也不要把 `outputs/` 下的每个目录当成当前方案。

## 第一小时怎么做

1. 先读 `docs/给接手人的说明.md`，了解当前结论和未解决问题。
2. 再读 `docs/TEST_HANDOFF.md` 和 `docs/TRAINING_HANDOFF.md`，分别确认测评和训练数据。
3. 需要启动实验时只使用 `docs/三条实验启动命令.md` 中的三条标准工作流。
4. 运行 `python3 scripts/verify_handoff.py`，检查关键文件、数量和链接目标。
5. 需要看结果时先打开 `outputs/final_writer_answer_summary.html`；需要看实验演进时打开 `outputs/write_refinement_dense/write_refinement_progress.html`。
6. 只有在 API 配置确认后，才做单个 LoCoMo session smoke；不要直接启动全量任务。

## 当前默认主线

- 写入方案：Round2 `refine_v2_coverage_chain`。
- 推荐 SFT 数据：`preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/`。
- 训练文件：`train.jsonl` 1,770 条，`validation.jsonl` 225 条。
- 完整测试口径：739 题；历史主矩阵：689 题。两者不能混算。
- 结果判断以 `outputs/experiment_matrix_registry.md` 为准；只有标为 `valid` 或明确标注的 auxiliary 结果才可进入比较表。

## 修改和清理边界

- 核心逻辑改 `memory_system/`；实验编排改 `scripts/`；默认 prompt 改 `prompts/`。
- `preference_optimization/datasets/` 是中性候选原档，`postprocessed/` 是可重建中间结果，不能把模型身份当成 chosen/rejected 标签。
- `outputs/` 是本地实验产物。不要删除主结果、summary、manifest、HTML 报告或训练材料；失败重跑目录不要计分。
- 不要把 `.env`、API key、完整 `outputs/` 或临时 PDF 放进交接包。
- 当前工作区已有未提交改动，不要执行 reset、checkout 或覆盖式清理。

## 已知阻塞

- Opus writer 的原六桶对照没有完整跑完，部分运行因 `403 insufficient_user_quota` 失败。
- `key-clean` / `no-KSV` 只覆盖 6 组、621 题，不能当作完整 8 组结论。
- `session_via_mem` 仍有先选错原文 session、导致 Answer 丢证据的风险。
- `scripts/rerun_qa_from_snapshot.py` 和 `scripts/build_gpt4o_mini_round2_sft_no_ksv.py` 含 null bytes；在确认归属前不要覆盖。
- `preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/README.md` 已是工作区已有删除状态；不要擅自恢复或永久删除。

## 继续工作的优先级

1. 先补 API 配置并完成一个单 session smoke。
2. 再复核 Round2 的 8 个 job；保持 689 和 739 两套协议分开。
3. 对推荐 SFT 做 schema 抽样、长度统计和小 checkpoint 训练。
4. 最后再决定是否补 Opus 缺失矩阵或做多 seed 稳定性实验。
