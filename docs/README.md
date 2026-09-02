# 文档入口

这里放项目交接、实验口径和目录说明。先读交接文档，再按需要进入实验或训练材料。

如果是新 agent 或第一次接手，先读根目录的 [AGENTS.md](../AGENTS.md)，再按下面顺序阅读。

| 文档 | 用途 |
| --- | --- |
| [交接说明_2026-08-21.md](交接说明_2026-08-21.md) | 当前进展、已确认结果、阻塞点和下一步 |
| [给接手人的说明.md](给接手人的说明.md) | 面向新接手人的简明入口，以及所有未解决问题 |
| [三条实验启动命令.md](三条实验启动命令.md) | Add-only、全程测评、已有 Add 后直接测评的三条标准命令 |
| [TEST_HANDOFF.md](TEST_HANDOFF.md) | 测试数据规模、测试口径、主结果和测试接续 |
| [TRAINING_HANDOFF.md](TRAINING_HANDOFF.md) | 训练 candidate archive、SFT 数量、字段和训练入口 |
| [OUTPUTS_GLOSSARY.md](OUTPUTS_GLOSSARY.md) | `outputs/` 目录名的人话解释和保留建议 |
| [PROJECT_LAYOUT.md](PROJECT_LAYOUT.md) | 源码、脚本、数据、产物和便携包的边界 |
| [WRITE_AND_SFT_METHOD.md](WRITE_AND_SFT_METHOD.md) | 写入探索、模型/代码职责和 SFT 数据构建链路 |
| [../outputs/experiment_matrix_registry.md](../outputs/experiment_matrix_registry.md) | writer x Answer 主实验的权威产物索引（本地输出目录） |
| [../preference_optimization/README.md](../preference_optimization/README.md) | Round2 偏好数据和后处理目录说明 |
| [../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/README.md](../preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/README.md) | no-KSV SFT 数据、schema 和训练约束 |

根目录的 `README.md` 是运行手册；`NEXT_STEPS.md` 和三个中文消融文档保留为历史过程记录。若与本目录的交接说明冲突，以交接说明和实验注册表中的 `valid` 记录为准。
