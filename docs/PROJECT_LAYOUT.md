# Project layout

## 目录边界

```text
story_add/
├── AGENTS.md                    接手规则、当前主线和禁止事项
├── memory_system/              核心库：Add、Store、Search、Answer、Eval
├── memory_cli.py               通用 benchmark 命令行入口
├── scripts/                    可复现实验脚本；按 README 中的任务分类使用
├── prompts/                    默认四桶、小说和实验 prompt
├── test_data/                  LoCoMo、HaluMem、Story QA 输入与小规模结果
├── web/                        LoCoMo 结果查看器
├── preference_optimization/    Round2 candidate、clean view、schema、SFT 材料
├── round2_add_only/            可复制到另一台机器的 Add-only 便携包
├── round2_add_retrieve_no_ksv/ 本地模型写入 + retrieval 的隔离包
├── opus_round2_sft_minimal_example/
│                               最小 SFT 样例和 retrieval reference
├── docs/                       交接和项目结构文档
├── outputs/                    本地实验产物（gitignore，不作为源码提交）
└── tmp/                        临时渲染/PDF/中间文件（gitignore）
```

环境变量名与配置分组记录在 README 和进展报告中；真实 `.env` 只保留在本机，不能进入 Git 或交接包。

## 使用规则

- 修改核心行为时优先改 `memory_system/`；实验编排和一次性汇总放在 `scripts/`，不要把实验逻辑复制进核心库。
- 新 prompt 放在 `prompts/` 或对应便携包的 `prompts/`；实验生成的 prompt variant 放在 `outputs/`，不回写默认 prompt。
- `preference_optimization/datasets/` 保存中性 candidate archive；`postprocessed/` 是可重建的 clean view，不把模型身份当成 preference label。
- `outputs/`、`tmp/`、本地 `.env` 和运行日志只用于本机复现；交接时引用 manifest、summary 和 README，不打包密钥或整棵 outputs。
- 便携包内部有自己的 `code/`、`tests/`、`schemas/`，保持自包含；只有回传 `final_store.json` 后，才在根仓库做统一 QA。

## 重要入口

| 目标 | 入口 |
| --- | --- |
| 通用 benchmark | `python3 memory_cli.py benchmark ...` |
| 单会话 smoke | `scripts/run_single_conversation.py` |
| 写入方案消融 | `scripts/run_write_ablation.py` |
| 复用快照重跑 QA | `scripts/rerun_qa_from_snapshot.py` |
| Round2 数据构建 | `scripts/build_preference_dataset.py`、`scripts/build_remaining_round2_preference_pairs.py` |
| key clean 后处理 | `scripts/postprocess_round2_keys.py` |
| no-KSV / 训练数据 | `preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/` |

## 产物命名建议

新实验目录使用 `<writer>_<scheme>_<answer>_<dataset>`，并在目录内保留 `manifest.json`、`summary.json`、日志和 checkpoint。不要用 `final`、`new`、`retry` 作为唯一标识；如果是重跑，补充日期或版本号。
