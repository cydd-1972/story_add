# 四个最终 QA 数据集信息报告

- 生成时间：2026-07-21 18:34:25
- 数据目录：`E:\Desktop\ScriptMem\Auto_memqa_bench\results`
- 文件数：4
- QA 总数：127
- 总体答案分布：A=37，B=24，C=10，D=21，E=19，F=16
- 中文答题提示：已统一为 `请在括号中给出唯一正确选项，例如：(X)。`

## 总览表

| 数据集 | QA数 | 文件大小 | A | B | C | D | E | F | 缺qa_id | 缺answer_text | 无证据 | 证据均值 | 证据唯一轮次 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trace1_final.json | 21 | 249,481 | 4 | 4 | 1 | 3 | 1 | 8 | 0 | 0 | 0 | 3.48 | 31 |
| trace3_final.json | 38 | 262,264 | 12 | 5 | 2 | 10 | 8 | 1 | 0 | 0 | 0 | 1.21 | 37 |
| trace5_final.json | 33 | 194,812 | 10 | 7 | 3 | 4 | 5 | 4 | 0 | 0 | 0 | 1.33 | 25 |
| trace6_final.json | 35 | 206,194 | 11 | 8 | 4 | 4 | 5 | 3 | 0 | 0 | 0 | 1.17 | 32 |

## 题型分布

### trace1_final.json
- label：Abstain=8，Fact Extraction (Multiple Dialogues)=6，Memory Update=5，Multi-hop=2
- category：1(Fact Extraction)=1，2(Fact Extraction (Multiple Dialogues))=7，3(Memory Update)=2，4(Temporal Reasoning)=2，5(Deep Memory Reasoning)=5，6(Adversarial Memory Reasoning)=2，7(Counterfactual/Compositional Reasoning)=2

### trace3_final.json
- label：Abstain=1，Fact Extraction (Multiple Dialogues)=20，Memory Update=9，Multi-hop=8
- category：1(Fact Extraction)=4，2(Fact Extraction (Multiple Dialogues))=5，3(Memory Update)=3，4(Temporal Reasoning)=6，5(Deep Memory Reasoning)=7，6(Adversarial Memory Reasoning)=6，7(Counterfactual/Compositional Reasoning)=7

### trace5_final.json
- label：Abstain=4，Fact Extraction (Multiple Dialogues)=11，Fact Extraction (Single Dialogue)=1，Memory Update=8，Multi-hop=9
- category：1(Fact Extraction)=6，2(Fact Extraction (Multiple Dialogues))=6，3(Memory Update)=4，4(Temporal Reasoning)=5，5(Deep Memory Reasoning)=5，6(Adversarial Memory Reasoning)=5，7(Counterfactual/Compositional Reasoning)=2

### trace6_final.json
- label：Abstain=3，Fact Extraction (Multiple Dialogues)=17，Memory Update=8，Multi-hop=7
- category：1(Fact Extraction)=5，2(Fact Extraction (Multiple Dialogues))=5，3(Memory Update)=3，4(Temporal Reasoning)=6，5(Deep Memory Reasoning)=3，6(Adversarial Memory Reasoning)=7，7(Counterfactual/Compositional Reasoning)=6

## 完整性与格式检查

### trace1_final.json
- 顶层 trace 数：1；conversation 条目粗计：150
- 选项数量分布：6项=21
- 中文提示覆盖：21/21；英文提示残留：0；英文 F 选项残留：0
- 缺少 `qa_id`：0；缺少 `answer_text`：0；无证据题：0；重复 `qa_id`：0
- `answer` 与 `answer_text` 匹配问题：0

### trace3_final.json
- 顶层 trace 数：1；conversation 条目粗计：142
- 选项数量分布：6项=38
- 中文提示覆盖：38/38；英文提示残留：0；英文 F 选项残留：0
- 缺少 `qa_id`：0；缺少 `answer_text`：0；无证据题：0；重复 `qa_id`：0
- `answer` 与 `answer_text` 匹配问题：0

### trace5_final.json
- 顶层 trace 数：1；conversation 条目粗计：88
- 选项数量分布：6项=33
- 中文提示覆盖：33/33；英文提示残留：0；英文 F 选项残留：0
- 缺少 `qa_id`：0；缺少 `answer_text`：0；无证据题：0；重复 `qa_id`：0
- `answer` 与 `answer_text` 匹配问题：0

### trace6_final.json
- 顶层 trace 数：1；conversation 条目粗计：96
- 选项数量分布：6项=35
- 中文提示覆盖：35/35；英文提示残留：0；英文 F 选项残留：0
- 缺少 `qa_id`：0；缺少 `answer_text`：0；无证据题：0；重复 `qa_id`：0
- `answer` 与 `answer_text` 匹配问题：0

## 结论

- 四个最终集已经是轻量化 QA 数据格式，适合直接用于评测或后续抽样检查。
- 英文尾句改成中文是合理的；目前四个文件中英文答题提示和英文 F 选项均无残留。
- 先前发现的 `qa_id` / `answer_text` 缺失问题已修复：四个文件缺失项均为 0。
- 答案与 `answer_text` 均匹配，未发现重复 `qa_id` 或无证据题。
