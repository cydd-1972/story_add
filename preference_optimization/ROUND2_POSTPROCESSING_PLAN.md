# Round 2 写入数据后处理实施方案

本文档基于当前 `preference_optimization/datasets/*` 里的真实字段和样本，说明哪些问题可以后处理修复，以及每类问题如何落成可执行 pipeline。

目标不是把 Opus 输出原样当金标，而是保留它的高覆盖和细粒度，把不稳定结构清掉，再生成 SFT / DPO 可用数据。

## 输入与输出

输入数据：

- `preference_optimization/datasets/novel_round2_516/records/*.jsonl`
- `preference_optimization/datasets/locomo_round2_conv3_10/records/*.jsonl`
- `preference_optimization/datasets/halumem_round2_user2_19/records/*.jsonl`
- 可选对照：对应 `final_stores/<writer_id>/*.json`

每条输入 record 的关键字段：

- `record_id`, `trajectory_id`, `unit_id`, `turn_index`
- `writer_candidates.opus_round2.facts[]`
- `writer_candidates.gpt4o_mini_round2.facts[]`
- `writer_candidates.<writer>.writer_input.retrieved_memory_by_bucket`

建议输出目录：

```text
preference_optimization/postprocessed/round2_clean_v1/
  records/*.jsonl
  manifests/*.json
  reports/*.json
  samples/*.json
```

建议输出的单条 clean fact：

```json
{
  "record_id": "...",
  "trajectory_id": "...",
  "unit_id": "...",
  "writer_id": "opus_round2",
  "source_fact": {
    "bucket_key": "Williams_Daniel.health",
    "fact_key": "Williams_Daniel.mental_health.current_state",
    "validity": "current"
  },
  "bucket_type": "profile",
  "subject_key": "williams_daniel",
  "predicate_key": "health.mental_status",
  "kind": "current_state",
  "status": "observed",
  "text": "As of July 15, 2036, Williams Daniel's mental health status is Relaxed, improved from a previous state of Stable due to embracing retirement.",
  "source_ids": ["D67:2", "D67:14"],
  "anchor_time": "2036-07-15",
  "effective_from": "2036-07-15",
  "effective_to": null,
  "supersedes": ["..."],
  "postprocess_flags": ["key_normalized", "validity_derived"]
}
```

## 1. 随机 parent/child UUID

### 数据表现

`final_stores` 里 parent/child id 是运行时随机生成的，例如：

```json
{
  "id": "parent_7df8e8d17dc145bba3f87c503c75fd24",
  "data": {
    "bucket_type": "profile",
    "bucket_key": "帕兹",
    "content": [
      {
        "id": "child_8c88221f5fe84b9499855c8c4f8233f6",
        "text": "[fact_key=帕兹.possession.camera] [kind=profile] [status=observed] [validity=current] :: 帕兹拥有一台老旧的胶卷相机，机身被磨得发亮，背带上沾着洗不掉的污渍",
        "anchor_time": "UNKNOWN"
      }
    ]
  }
}
```

这些 UUID 不表达语义，只表达某次运行的落库身份。

### 可执行方案

1. 训练 target 中删除 `id`、parent id、child id。
2. 如需要稳定引用，后处理生成 deterministic id：

```python
parent_key = f"{bucket_type}::{subject_key}"
child_key = f"{parent_key}::{predicate_key}"
parent_id = sha1(parent_key).hexdigest()[:16]
child_id = sha1(child_key).hexdigest()[:16]
```

3. DPO / SFT 只训练 clean fact，不训练 `ADD/UPDATE/id`。

### 输出变化

保留：

- `subject_key`
- `predicate_key`
- `text`
- `source_ids`

删除：

- `parent_...`
- `child_...`
- runtime `action`

## 2. `validity` 不可靠

### 数据表现

`validity` 是 writer 生成的，不是代码推导出来的。HaluMem 的状态链里，多条不同时间的状态都被标成 `current`。

样本来自 `halumem_round2_user2_19/records/1b846c59-456e-9550-dffd-4d23f1eca81f.jsonl`：

```json
{
  "record_id": "1b846c59-456e-9550-dffd-4d23f1eca81f:S2",
  "bucket_key": "williams_daniel",
  "fact_key": "mental_health",
  "kind": "current_state",
  "validity": "current",
  "text": "As of Sep 05, 2025, Williams Daniel's mental health condition is stressed with no mental health issues."
}
```

```json
{
  "record_id": "1b846c59-456e-9550-dffd-4d23f1eca81f:S6",
  "bucket_key": "williams_daniel.career",
  "fact_key": "williams_daniel.mental_health",
  "kind": "current_state",
  "validity": "current",
  "text": "As of March 15, 2026, Williams Daniel's mental health has improved significantly, feeling less stressed and more capable of handling career demands."
}
```

```json
{
  "record_id": "1b846c59-456e-9550-dffd-4d23f1eca81f:S67",
  "bucket_key": "Williams_Daniel.health",
  "fact_key": "Williams_Daniel.mental_health.current_state",
  "kind": "current_state",
  "validity": "current",
  "text": "As of July 15, 2036, Williams Daniel's mental health status is Relaxed, improved from a previous state of Stable due to embracing retirement."
}
```

问题不只是 `validity=current`，还包括 key 漂移：同一属性被写在 `williams_daniel`、`williams_daniel.career`、`Williams_Daniel.health` 三个 parent 下。

### 可执行方案

1. 输入阶段保留原始 `validity` 到 `source_fact.validity`，但不作为 clean target。
2. 先规范 key：

```python
subject_key = canonicalize_subject(bucket_key, fact_key, text)
predicate_key = canonicalize_predicate(fact_key, text)
```

3. 对 `kind in {"current_state", "profile", "preference", "habit"}` 且 predicate 是可变槽位的 fact 建版本链：

```python
chain_key = (trajectory_id, subject_key, predicate_key)
facts = sorted(facts, key=lambda x: x.anchor_time or date_in_text(x.text))
for prev, cur in pairwise(facts):
    prev.effective_to = cur.effective_from
    cur.supersedes.append(prev.clean_fact_id)
```

4. 对 `kind in {"event", "transition", "attempt"}` 不做覆盖，只保留历史事件：

```python
effective_from = date_in_text(text) or anchor_time
effective_to = effective_from
```

5. 对 `kind == "plan"` 或 `status == "planned"`：

```python
derived_validity = "pending"
```

6. 输出 `derived_validity/effective_from/effective_to/supersedes`，不要输出 writer 原始 `validity` 作为训练 target。

## 3. 同义/近义 `fact_key` 分裂

### 数据表现

同一属性会有多种 key：

- `mental_health`
- `williams_daniel.mental_health`
- `Williams_Daniel.mental_health.current_state`

同一事实也会以不同 `bucket_key/fact_key` 重复出现。LoCoMo 样本：

```json
{
  "record_id": "conv-41:D9",
  "bucket_type": "timeline",
  "bucket_key": "john.career_consideration",
  "fact_key": "plan.2023-04-02.policymaking_consideration",
  "text": "As of 2 April 2023, John is considering going into policymaking because of his degree and his passion for making a positive impact."
}
```

```json
{
  "record_id": "conv-41:D11",
  "bucket_type": "profile",
  "bucket_key": "john.career_plans",
  "fact_key": "john.career.policymaking_consideration",
  "text": "As of 2 April 2023, John is considering going into policymaking because of his degree and his passion for making a positive impact."
}
```

这两条 text 完全相同，但 key 不同，原 pipeline 会把它们当不同 child。

### 可执行方案

1. 建立 `predicate_alias_map.yaml`：

```yaml
mental_health:
  - mental_health
  - mental_health.current_state
  - health.mental_status
job_title:
  - job_title
  - career.job_title
  - employment.job_title
reading_preference:
  - reading
  - reading_preferences
  - preference.reading
```

2. 规则抽 predicate：

```python
raw = normalize(fact_key)
raw = remove_subject_prefix(raw, subject_key)
raw = remove_date_tokens(raw)
predicate_key = alias_lookup(raw) or classify_predicate_from_text(text)
```

3. 对同 `trajectory_id + subject_key + predicate_key + normalized_text` 的 fact 合并。
4. 合并时保留更好的 bucket/kind/status：

```python
bucket_type = majority_or_priority(["profile", "preference", "timeline", "relationship", "evidence"])
source_ids = sorted_union(all_source_ids)
text = choose_longer_self_contained_text(candidates)
```

## 4. `bucket_key` 过碎

### 数据表现

Opus 写入 parent 明显偏碎。当前 final store 统计：

| 数据集 | Opus parents | Opus children | child / parent | 单 child parent |
| --- | ---: | ---: | ---: | ---: |
| 小说 | 1,757 | 5,121 | 2.91 | 901 |
| LoCoMo | 2,031 | 3,124 | 1.54 | 1,503 |
| HaluMem | 9,084 | 19,968 | 2.20 | 6,350 |

LoCoMo 中 John 一个主体下出现大量 parent 变体：

```text
John
John.activities
john.activities
john.political_interests
john.career_consideration
john.career_plans
john.road_trip
```

HaluMem 中也类似：

```text
williams_daniel
williams_daniel.career
Williams_Daniel.career
Williams_Daniel.health
williams_daniel.storytelling_philosophy
Williams_Daniel.work_approach
```

这说明 `bucket_key` 同时承担了 subject 和 predicate，导致 parent 膨胀。

### 可执行方案

1. 对每条 fact 生成稳定 `subject_key`。

```python
subject_key = normalize_person_or_entity(
    leading_entity_from_bucket_key(bucket_key)
    or leading_entity_from_fact_key(fact_key)
    or named_entity_from_text(text)
)
```

2. parent 重新定义：

```python
if bucket_type in {"profile", "preference", "evidence"}:
    clean_parent_key = subject_key
elif bucket_type == "relationship":
    clean_parent_key = sorted_pair(subject_a, subject_b)
elif bucket_type == "timeline":
    clean_parent_key = subject_key
elif bucket_type == "list":
    clean_parent_key = canonical_list_name(text, bucket_key)
```

3. 原始 `bucket_key` 移到审计字段：

```json
"source_fact": {"bucket_key": "williams_daniel.career"}
```

4. `predicate_key` 表达属性差异：

```json
{
  "subject_key": "williams_daniel",
  "predicate_key": "career.job_title"
}
```

## 5. 重复 fact / paraphrase fact

### 数据表现

Opus 有完全重复和近似重复。小说中同一公共背景跨 trace 重复：

```text
帕兹是战地记者。
```

出现 18 次，`bucket_key=帕兹`、`fact_key=帕兹.identity`，source_ids 来自不同 trace。

LoCoMo 中同一文本在同一 trajectory 内不同 turn 复现：

```text
Last weekend before 7 April 2023, Maria participated in a 5k charity run for a homeless shelter.
```

一次是：

```json
{"record_id": "conv-41:D10", "bucket_key": "maria.5k_charity_run", "fact_key": "maria.5k_charity_run.event"}
```

另一次是：

```json
{"record_id": "conv-41:D11", "bucket_key": "maria.charity_run", "fact_key": "event.2023-04-01.5k_charity_run"}
```

### 可执行方案

分三层去重：

1. exact 去重：

```python
dedup_key = (trajectory_id, subject_key, predicate_key, normalize_text(text))
```

2. 同 source 同槽位去重：

```python
dedup_key = (trajectory_id, tuple(sorted(source_ids)), subject_key, predicate_key)
```

3. embedding 相似度去重：

```python
if cosine(embedding(text_a), embedding(text_b)) >= 0.92:
    if same_subject_predicate_or_same_source(a, b):
        merge(a, b)
```

合并策略：

- `source_ids` 取并集
- `text` 选更自包含、更有日期、更长但不冗余的一条
- `postprocess_flags += ["dedup_merged"]`
- 被合并项写入 `merged_from`

不要跨不同 `trajectory_id` 做默认去重。小说 21 条 trajectory 可能共享开头设定，但作为不同训练样本可以保留；只有做全局知识库压缩时才跨 trace merge。

## 6. 占位/非法枚举值

### 数据表现

Opus 的非法枚举很少，但不是零。HaluMem Opus 有 24 条 bad enum，例如：

```json
{
  "record_id": "4fd09df4-d0df-ff7e-bb39-5f4faedfac2c:S28",
  "bucket_type": "profile",
  "bucket_key": "sharon_brown",
  "fact_key": "goal.vr_standard_training",
  "kind": "goal",
  "status": "asserted",
  "validity": "current",
  "text": "Sharon Brown hopes that in the long term, VR will become a standard part of training at her academy..."
}
```

```json
{
  "record_id": "52e6d9cd-f63e-4065-cbaf-a20347590e07:S46",
  "bucket_type": "preference",
  "bucket_key": "oleksandr.yoga_aspects",
  "fact_key": "preference.flexibility_and_strength",
  "kind": "preference",
  "status": "reported",
  "validity": "hypothetical"
}
```

4o 的非法枚举更严重，HaluMem 里有大量 `kind=K/status=M/validity=V`，所以这一步必须作为通用清洗器存在。

### 可执行方案

1. 枚举白名单：

```python
ALLOWED_KIND = {"profile", "current_state", "transition", "event", "plan", "attempt", "list", "relationship", "preference", "habit", "evidence", "observation", "rule"}
ALLOWED_STATUS = {"observed", "asserted", "reported", "planned", "hypothetical"}
```

2. 映射规则：

```python
kind_map = {
    "goal": "plan",
    "K": infer_kind(bucket_type, text),
    "Persona Memory": "profile",
    "Event Memory": "event"
}
status_map = {
    "M": infer_status(text),
    "pending": "planned",
    "current": "observed",
    "resolved": "observed"
}
```

3. `validity` 不进入 target，只进入审计字段：

```python
source_fact_validity = raw_validity
derived_validity = derive_validity(kind, status, text, anchor_time)
```

4. 无法修的样本：

```python
postprocess_flags += ["invalid_enum_unresolved"]
drop_from_sft = True
```

## 7. 空写样本

### 数据表现

Opus 空写统计：

| 数据集 | Opus 空写 |
| --- | ---: |
| 小说 | 3 / 516 |
| LoCoMo | 0 / 234 |
| HaluMem | 34 / 1,245 |

小说样本：

```json
{
  "record_id": "3fedda0c-5fcf-54c9-8006-9a15c2edd99f:T0011",
  "unit_id": "S0011",
  "raw_response": "```json\n{\"facts\": []}\n```",
  "api_error": null,
  "parse_error": null
}
```

这类不是 API 失败，而是模型明确返回空 facts。

### 可执行方案

1. 从 `conversation_ref` 取 current_turn 原文。
2. 用规则判定 current_turn 是否有可写事实：

```python
fact_trigger = has_named_entity(text) or has_date_number(text) or has_state_change(text) or has_preference_relation_event(text)
```

3. 分类：

```python
if fact_count == 0 and not fact_trigger:
    keep_as_valid_empty = True
elif fact_count == 0 and fact_trigger:
    mark = "empty_but_should_write"
    drop_from_sft = True
    candidate_for_rerun = True
```

4. DPO 时：

- 真无事实：可作为空写正样本
- 漏写：作为 rejected 或 rerun 样本

## 8. `source_ids` 格式/缺失

### 数据表现

当前 Opus archive 里 LoCoMo 和 HaluMem 的 `source_ids` 都可对齐。小说有少量 typo，4 / 5,127 条检测不到原文 ID。

样本：

```json
{
  "record_id": "0eb40e80-0c2b-58fb-8ca7-376b9d2c0740:T0006",
  "source_ids": ["0eb40e80-0c2b-56fb-8ca7-376b9d2c0740:T0006:B1"],
  "text": "The iron door where Karina stopped is rusted with peeling paint..."
}
```

正确 trajectory 前缀应是：

```text
0eb40e80-0c2b-58fb-8ca7-376b9d2c0740
```

模型输出里漏了 `58fb` 的一个字符，变成 `56fb` 或 `5fb`。

### 可执行方案

1. 对每条 fact 校验：

```python
valid_source_ids = collect_ids_from_conversation(conversation_ref)
for sid in source_ids:
    if sid not in valid_source_ids:
        mark_bad(sid)
```

2. 尝试同 unit 内修复：

```python
candidate = nearest_id_by_edit_distance(
    bad_sid,
    valid_source_ids_for_same_unit_and_role(unit_id, role_suffix="B1")
)
if distance <= 3:
    replace_source_id(bad_sid, candidate)
else:
    drop_or_flag_fact()
```

3. 如果无法确定：

```python
postprocess_flags += ["source_id_unresolved"]
drop_from_sft = True
```

4. 输出修复报告：

```json
{
  "source_id_repaired": 4,
  "source_id_unresolved": 0
}
```

## 9. 推荐落地顺序

最小可执行版本按这个顺序做：

1. `flatten_candidates.py`：把三套 `records/*.jsonl` 展开成 fact-level JSONL。
2. `validate_sources.py`：校验并修复 `source_ids`。
3. `normalize_keys.py`：生成 `subject_key/predicate_key`，保留原始 key。
4. `normalize_enums.py`：修 `kind/status`，删除 target 里的原始 `validity`。
5. `dedup_facts.py`：exact + same-source + embedding 去重。
6. `build_version_chains.py`：对 state/profile/preference 类槽位生成 `effective_from/effective_to/supersedes`。
7. `export_sft.py`：输出 SFT target。
8. `export_dpo_pairs.py`：按 session 生成 4o vs Opus 或 clean-vs-raw 的 preference pair。

建议命令形态：

```bash
python3 scripts/postprocess_round2_candidates.py \
  --input-root preference_optimization/datasets \
  --output-root preference_optimization/postprocessed/round2_clean_v1 \
  --writers opus_round2,gpt4o_mini_round2 \
  --repair-source-ids \
  --normalize-keys \
  --dedup exact,same_source,embedding \
  --build-version-chains
```

输出给训练的 target 建议是：

```json
{
  "facts": [
    {
      "bucket_type": "profile",
      "subject_key": "williams_daniel",
      "predicate_key": "career.job_title",
      "kind": "current_state",
      "status": "observed",
      "text": "As of July 5, 2036, Williams Daniel's job title is Mentor and Advisor.",
      "source_ids": ["D66:1", "D66:3", "D66:11"]
    }
  ]
}
```

不建议进入训练 target 的字段：

- runtime parent / child UUID
- runtime `ADD/UPDATE`
- writer 原始 `validity`
- 未清洗的自由 `bucket_key/fact_key`
- 无法对齐的 `source_ids`

## 10. 一句话结论

这批数据最值得救的是 Opus 的事实覆盖和自包含 `text`；最应该后处理掉的是 runtime id、自由 key 漂移、原始 `validity` 和重复节点。只要先把 `subject_key/predicate_key` 做稳，版本链、去重和 SFT target 都能比较直接地落地。
