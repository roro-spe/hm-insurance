# 知识库素材目录

把需要被检索的保险资料放在这里，然后执行建库脚本：

```bash
cd agent-service
uv run python scripts/build_kb.py            # 增量写入
uv run python scripts/build_kb.py --drop     # 清空后全量重建
```

支持格式（由 MinerU 解析）：`pdf`、`doc/docx`、`ppt/pptx`、`xls/xlsx`、`html`、`png/jpg`。

建议放：各产品的保险条款、投保须知、理赔指引、常见问题等。
扫描件（图片型 PDF）请加 `--ocr` 参数。

> 注意：更换向量模型（EMBEDDING_PROVIDER / EMBEDDING_MODEL）后必须带 `--drop` 全量重建，
> 因为不同模型的向量维度与语义空间不兼容。
