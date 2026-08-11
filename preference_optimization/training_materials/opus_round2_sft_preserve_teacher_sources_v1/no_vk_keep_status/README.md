# no_vk_keep_status

这是 status 消融版本：删除 `kind` 和 `validity`，保留 `status`。除 target 多一个 `status` 字段外，它与 `no_ksv` 使用相同 conversation split、输入和 28,390 条 Opus teacher facts。

请把它和 `no_ksv` 作为两个独立实验训练，不要直接混合，因为同一输入对应不同输出 schema。训练时只对 assistant tokens 计算 loss；Qwen 使用 non-thinking chat template。推理时以本目录的 `prompt.txt` 和 `target_schema.json` 为准，ADD/UPDATE、UUID、时间字段和 parent-child 组装仍由本地代码处理。

该 preserved-source 版本有 4 个小说 source ID 含 teacher UUID 拼写错误，不能将“每个 source ID 必须解析成功”设为训练 loader 的硬断言。完整输入输出、运行时 upsert 和已知限制见上一级 `README.md`。
