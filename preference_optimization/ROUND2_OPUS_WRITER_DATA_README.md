# Round 2 Opus 写入数据说明

这份文档用来说明当前 Round 2 写入数据是怎么产生的、字段分别来自 writer 还是本地代码，以及 Opus 写入结果目前暴露出的主要问题。它面向后续做 SFT / DPO / 人工抽查的人，不把模型身份直接等同于 preference label。

## 1. Round 2 写入 prompt

Round 2 的核心变化是：**一次 session 只调用一次 coordinated writer**。模型不再分别跑六个 bucket prompt，而是在同一个 prompt 里先抽取 flat facts，再给每条 fact 指定 owner bucket。代码随后把 flat facts 组装成 parent/child memory store。

标准 LoCoMo / HaluMem prompt 文件：

- `preference_optimization/datasets/locomo_round2_conv3_10/prompts/opus_round2.txt`
- `preference_optimization/datasets/halumem_round2_user2_19/prompts/opus_round2.txt`

小说 prompt 文件：

- `preference_optimization/datasets/novel_round2_516/prompts/opus_round2.txt`

小说版本在标准 prompt 前额外加入 interactive-fiction context：`speakerA` 是玩家侧输入，`speakerB` 是叙事引擎；第二人称 `you` 指玩家控制的主角；speakerB 不能被当成角色写入；玩家选择和叙事结果要分开保存；静态身份/物品/关系不要因为出现在剧情里就强行塞进 timeline。

标准 Round 2 prompt 的核心内容如下：

```text
You are the sole coordinated writer for a six-bucket QA memory system.

## Goal

Produce a lossless atomic fact layer from current_turn, then route every fact to
exactly one owner bucket. Do not summarize a long turn into a few themes. Do not
duplicate one proposition across buckets or create paraphrase variants within a
bucket. History only resolves references. Retrieved memory only identifies
canonical parents, exact children and explicitly supported before-states.

## Mandatory coverage pass

Silently inventory current_turn sentence by sentence before emitting JSON. Preserve
every directly supported proposition that could distinguish two QA answers:

1. each entity attribute, identity, role, relation, preference, possession or goal;
2. each action, attempt, choice, instruction, statement and its exact result;
3. each named person/object/place/clue plus provenance and discriminating attributes;
4. every number, date, duration, direction, location, negation and uncertainty;
5. each old value, trigger and new value in an update;
6. both independently retrievable premises of a causal, comparison, motive or
   multi-hop relation. Store a derived link only when current_turn explicitly says it.

Every factual current message should support at least one child unless it contains
only atmosphere, style, repetition or unsupported speculation. Long assistant
messages usually require several atomic children; never impose a small fact budget.
As a final check, ask whether a question could quote a concrete noun, verb, date,
reason, before/after value or outcome that is absent. If yes, add it.

## Exclusive owner buckets

- `timeline`: dated/ordered events, actions and outcomes, plans and attempts, and
  explicit changes of state, belief, knowledge, location, profile or relationship.
- `list`: an explicitly persistent set with at least two members, or a retrieved
  set receiving/removing a member. Not scene objects, answer options or event steps.
- `relationship`: explicit family, friendship, partner, professional or group edge.
  Not co-occurrence, conversation, transaction or a vague relationship claim.
- `preference`: explicit like, dislike, interest, attitude or recurring habit. Not
  a one-time choice, plan, advice or recommendation.
- `profile`: stable identity, name, occupation, education, background, durable
  ability, home base or long-term goal. Not temporary states or guesses.
- `evidence`: concrete residual observation, attributed statement, object detail,
  rule, causal premise or undated action not owned above.

Use the first matching owner in this order: timeline, list, relationship,
preference, profile, evidence.

## Canonicalization and retrieval

Use one stable parent key per entity, relationship, set, event thread or named clue.
If a retrieved parent is the same topic, UPDATE it exactly. If a retrieved child
already expresses the proposition, UPDATE that child and append sources instead of
adding a paraphrase. Repeated descriptions of one event, rule or clue must not
become near-duplicate children that compete in Top-K retrieval.

Every child must be understandable and searchable without metadata. Put the exact
date/time from current_turn in the natural sentence whenever available. For a past
fact say `On DATE, ...`; for current state say `As of DATE, ...`; for a transition
say `On DATE, SUBJECT changed from OLD to NEW because TRIGGER`. Never rely on
anchor_time/source_ids alone to carry time. Preserve exact names, verbs, objects,
numbers, directions, locations, uncertainty and negation.

For an explicit state sequence preserve:
- one canonical `current_state` child for the latest supported value;
- one dated `transition` child per real change with old value, trigger and new value;
- one dated `attempt` child per test with exact input and exact observed outcome.

Do not replace historical truth with the latest value. Do not merge incompatible
versions into a generic summary. Never infer negative/unknown facts from silence,
turn an attempt into success, or turn a plan into completion.

## Flat fact format

Each fact contains one subject-relation-object proposition or one complete
old-trigger-new transition. `text` is a self-contained natural sentence without
tags. Local code will add tags and assemble parent-child operations.

Allowed K: profile, current_state, transition, event, plan, attempt, list,
relationship, preference, habit, evidence, observation, rule.
Allowed M: observed, asserted, reported, planned, hypothetical.
Allowed V: current, historical, pending, resolved, unknown.

Each fact must include at least one exact current_turn message id in source_ids.

## Output

Return `{"facts": [...]}` and nothing else. Empty is `{"facts": []}`. Never emit
parent ids, child ids, actions or nested content arrays. Local code assembles them.

Each flat fact is:
{"bucket_type":"one of the six","bucket_key":"canonical entity/topic","fact_key":"stable subject.predicate or event.date.predicate key","kind":"K","status":"M","validity":"V","text":"self-contained natural sentence with explicit date when known","source_ids":["current message id"]}

When a retrieved fact with the same meaning exists, copy its bucket_key and the
`fact_key` shown in its text exactly. Use the same fact_key for a current value that
must be replaced; use a distinct date/event-specific fact_key for historical
transitions and attempts. Never duplicate a proposition in this response.
```

## 2. Round 2 数据字段解释

当前 preference 数据目录：

| 数据集 | 路径 | 规模 |
| --- | --- | ---: |
| 小说 | `preference_optimization/datasets/novel_round2_516` | 21 trajectories / 516 sessions |
| LoCoMo | `preference_optimization/datasets/locomo_round2_conv3_10` | conv3-conv10 / 234 sessions |
| HaluMem | `preference_optimization/datasets/halumem_round2_user2_19` | user2-user19 / 1,245 sessions |

每条 record 的主要结构：

| 字段 | 来源 | 说明 |
| --- | --- | --- |
| `record_id` | 代码 | preference record 的稳定 ID。 |
| `trajectory_id` | 代码 | 同一套 conversation / trace 的 ID。 |
| `turn_index` / `session_index` / `unit_id` | 代码 | 当前 session 在 trajectory 内的位置。 |
| `conversation_ref` | 代码 | 指向原始对话文件和对应 record。 |
| `writer_candidates` | 代码容器 | 同一个输入下的多个 writer candidate，目前通常包含 `gpt4o_mini_round2` 和 `opus_round2`。 |
| `preference` | 代码初始化，之后人工/模型填写 | 初始是 `unlabeled`，不要因为 writer 是 Opus 就默认 chosen。 |

`writer_candidates.<writer_id>` 的字段：

| 字段 | 来源 | 说明 |
| --- | --- | --- |
| `writer_id` | 代码 | 例如 `opus_round2`、`gpt4o_mini_round2`。 |
| `model` | 代码 | 实际调用的 writer model 名。 |
| `scheme` | 代码 | 写入方案名，例如 `refine_v2_coverage_chain`；小说是 `refine_v2_coverage_chain_interactive_novel`。 |
| `raw_response` | writer | 模型原始 JSON 文本。 |
| `facts` | writer 输出，经代码解析 | 模型输出的 flat facts 列表；这是 SFT 最直接的候选 target。 |
| `fact_count` | 代码 | `facts` 数量。 |
| `api_error` / `parse_error` / `parse_mode` | 代码 | API 和解析状态；当前三个 archive 都通过 validation。 |
| `elapsed_ms` | 代码 | 单次 writer 调用耗时。 |
| `writer_input` | 代码 | 记录 prompt hash、历史 source ids、按 bucket 检索到的旧记忆。注意这里不是完整 prompt 文本。 |
| `provenance` | 代码 | 产物来源、run path、原始 add row 等追溯信息。 |

单条 `facts[]` 的字段归属：

| 字段 | 谁决定 | 说明 |
| --- | --- | --- |
| `bucket_type` | writer 先写，代码可按 `kind` 修正 | 六桶之一：`timeline/list/relationship/preference/profile/evidence`。如果 `kind` 是已知类型，代码会把它路由到对应 bucket。 |
| `bucket_key` | writer 写，代码只做少量清洗 | parent node 的稳定语义 key。代码会把 `speakerA/speakerB` 这类明显角色标签改写，但不会做复杂同义合并。 |
| `fact_key` | writer 写，缺失时代码 fallback | child node 的稳定语义 key。代码要求同 parent 下 `fact_key` 相同才可能 UPDATE 旧 child。 |
| `kind` | writer 写，代码做枚举修正 | 事实类型，如 `profile/current_state/transition/event/plan/attempt/evidence`。 |
| `status` | writer 写，代码做枚举修正 | 认识状态，如 `observed/asserted/reported/planned/hypothetical`。 |
| `validity` | writer 写，代码做枚举修正 | 时态有效性，如 `current/historical/pending/resolved/unknown`。目前不建议把它当成可靠标签直接训练。 |
| `text` | writer 写 | 自包含自然语言记忆，后续会参与 embedding / retrieve。 |
| `source_ids` | writer 选择，代码校验 | 必须来自当前 session 的 message id；UPDATE 时代码会 merge 历史 source ids。 |

本地代码额外生成的 memory store 字段：

| 字段 | 来源 | 说明 |
| --- | --- | --- |
| `id` | 代码 | parent / child 运行时 UUID，不适合当 SFT target。 |
| `action` | 代码 | `ADD` 或 `UPDATE`。writer 不直接输出 action；代码根据是否找到同 `bucket_type + bucket_key` parent 决定。 |
| `content` | 代码 | 把同 `bucket_type + bucket_key` 的 facts 聚合成 parent 的 child 列表。 |
| child `text` tags | 代码包裹 writer 字段 | 形式是 `[fact_key=...] [kind=...] [status=...] [validity=...] :: natural text`。 |
| `anchor_time` | 代码 | 从 session metadata 的 `date_time/start_time/end_time` 解析；小说多为 `UNKNOWN`。 |
| `resolved_time` | 代码 | 只解析有限相对时间，如 yesterday / tomorrow / last week / next month。 |

一个 Opus Round 2 child 示例：

```json
{
  "bucket_type": "profile",
  "bucket_key": "帕兹",
  "fact_key": "帕兹.possession.camera",
  "kind": "profile",
  "status": "observed",
  "validity": "current",
  "text": "帕兹拥有一台老旧的胶卷相机，机身被磨得发亮，背带上沾着洗不掉的污渍",
  "source_ids": ["0eb40e80-0c2b-58fb-8ca7-376b9d2c0740:T0001:B1"]
}
```

落库后会变成：

```json
{
  "id": "child_...",
  "text": "[fact_key=帕兹.possession.camera] [kind=profile] [status=observed] [validity=current] :: 帕兹拥有一台老旧的胶卷相机，机身被磨得发亮，背带上沾着洗不掉的污渍",
  "source_ids": ["0eb40e80-0c2b-58fb-8ca7-376b9d2c0740:T0001:B1"],
  "anchor_time": "UNKNOWN",
  "resolved_time": "UNKNOWN"
}
```

## 3. 目前 Opus 写入数据的问题

Opus 的优势很明确：覆盖率高、细节更完整、关系和证据写得更像可检索事实。但这批数据不能直接“全量当金标”，主要问题如下。

| 问题 | 表现 | 影响 | 处理建议 |
| --- | --- | --- | --- |
| 写得明显更多 | 小说 5,127 facts vs 4o 2,923；LoCoMo 3,128 vs 1,668；HaluMem 20,135 vs 12,435。 | recall 更高，但训练时会放大冗余和噪声。 | 做语义去重、低价值事实过滤，再进入 SFT。 |
| parent 过碎 | 同一实体/属性经常被写成多个 `bucket_key`，例如人物、人物偏好、人物活动拆成多个 parent。 | UPDATE 依赖同 parent；key 一碎，旧事实很难被覆盖，只会新增。 | 训练前规范 `subject_key/predicate_key`，不要直接相信自由 `bucket_key/fact_key`。 |
| `validity` 不可靠 | 多个不同日期的状态都可能被标成 `current`；旧状态不会被代码自动关掉。 | HaluMem 这类时间状态题容易被后续状态干扰。 | 不建议把 writer 生成的 `validity` 作为强监督；应由代码用 `anchor_time + stable key` 推版本链。 |
| `fact_key` 是自由文本 | 同一含义可能写成 `reading`、`reading_preferences`、`person.reading_preferences`。 | 检索和 UPDATE 都无法知道它们是同一属性链。 | 做 canonical key normalization；至少拆成 `subject_key` 和 `predicate_key`。 |
| UPDATE 依赖检索结果 | 只有 Add 阶段检索到同 `bucket_key` parent，且同 `fact_key` child，代码才会复用旧节点。 | 漏检或换名会产生近重复节点。 | preference 打标时要看“能不能稳定更新”，不要只看单 turn 文本漂亮。 |
| 小说仍有少量空写 | Opus 小说 3/516 个 session 空写，HaluMem 34/1245 个 session 空写。 | 空写可能来自无事实 turn，也可能来自模型保守或安全/格式问题。 | 空写要单独标注：确实无事实可保留为好样本，否则作为 rejected / repair 样本。 |
| HaluMem 上 Opus 不总是赢 | 在已有 QA 结果里，HaluMem 上 4o writer 反而更高。 | 说明“更强 writer 写更多”不必然更好，状态冲突会抵消覆盖收益。 | HaluMem 优先筛状态链、时间一致性和过期状态处理样本。 |

总体判断：

- **可以用 Opus Round 2 做高质量候选轨迹来源**，尤其适合教模型“哪些细节值得写入、如何写成可检索事实”。
- **不要直接训练随机 parent/child UUID、`action`、或未清洗的 `validity`**；这些更应该由代码或后处理生成。
- **最适合训练的 target 是清洗后的 flat facts**：`bucket_type/bucket_key/fact_key/kind/status/text/source_ids`，其中 key 和 status 需要再做一致化。
- **最适合做 DPO 的比较单位不是单条 fact，而是同一 session 下两个 writer 的整组 facts**，再结合 QA evidence 判断哪组更完整、更少冲突、更利于下游回答。

## 4. 后续筛选建议

建议先把 Opus 数据分成四类：

| 类别 | 保留策略 |
| --- | --- |
| 明确支持 QA 且无冲突的事实 | 高优先级 SFT 正样本。 |
| Opus 对、4o 漏的 facts | 高价值 preference 样本，尤其适合 DPO。 |
| 多版本状态链 facts | 暂不直接训练 `validity`，先做 stable key 和 effective time 后处理。 |
| 重复、装饰性、key 分裂、误关系 facts | 去重或作为 rejected 样本。 |

如果要用这批数据微调 Qwen，推荐 target 先收敛成：

```json
{
  "facts": [
    {
      "bucket_type": "profile|timeline|list|relationship|preference|evidence",
      "bucket_key": "canonical topic",
      "fact_key": "stable subject.predicate key",
      "kind": "profile|current_state|transition|event|plan|attempt|list|relationship|preference|habit|evidence|observation|rule",
      "status": "observed|asserted|reported|planned|hypothetical",
      "text": "self-contained memory sentence",
      "source_ids": ["current message id"]
    }
  ]
}
```

也就是说：先把 `validity` 从强 target 里拿掉，把时间有效性留给后处理版本链；模型主要学习“从对话中抽什么、怎么命名、怎么写成 memory-only 可检索事实”。
