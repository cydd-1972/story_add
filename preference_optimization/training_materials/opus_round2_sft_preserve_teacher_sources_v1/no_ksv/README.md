# no_ksv

这是推荐的 Opus Round2 chat-SFT target：删除 `kind`、`status`、`validity` 三个字段，保留 `bucket_type`、`subject_key`、`predicate_key`、`text` 和 `source_ids`。

训练时直接加载 `train.jsonl` / `validation.jsonl` 的 `messages`，只对 assistant tokens 计算 loss；Qwen 使用 non-thinking chat template。推理时使用本目录的 `prompt.txt` 和 `target_schema.json`，模型只输出 flat `facts`，ADD/UPDATE、UUID、时间字段和 parent-child 组装均由本地代码处理。

该 preserved-source 版本完整保留 28,390 条 Opus facts 和全部 teacher source IDs；4 个小说 source ID 含 teacher UUID 拼写错误，不能将“每个 source ID 必须解析成功”设为训练 loader 的硬断言。完整输入输出、运行时 upsert 和已知限制见上一级 `README.md`。
