"""离线构建 RAG 知识库（Day07 的「构建知识库」阶段）。

流程：MinerU 解析文档 -> 切分 -> 向量化 -> 写入 Milvus。

在 agent-service 目录下执行：
    uv run python scripts/build_kb.py                # 增量写入（默认）
    uv run python scripts/build_kb.py --drop         # 先清空 collection 再全量重建
    uv run python scripts/build_kb.py --dir data/docs --ocr   # 指定目录并对扫描件开启 OCR

前置条件：Milvus 已启动（deploy/docker-compose.yml），且 .env 中已配置
MINERU_TOKEN、DASHSCOPE_API_KEY、MILVUS_URI。
"""

import argparse
import sys
from pathlib import Path

# 支持以 `python scripts/build_kb.py` 方式直接运行（否则 sys.path 中不含项目根目录）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.infra.vectorstore import build_vectorstore  # noqa: E402
from app.modules.knowledge.service import KnowledgeService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="构建保险知识库（RAG 离线阶段）")
    parser.add_argument("--dir", dest="data_dir", default=None, help="素材目录，默认取 .env 的 RAG_DATA_DIR")
    parser.add_argument("--ocr", action="store_true", help="对扫描件/图片型 PDF 开启 OCR")
    parser.add_argument("--drop", action="store_true", help="先删除同名 collection 再全量重建")
    args = parser.parse_args()

    configure_logging(settings.logging.level)
    logger = get_logger("build_kb")

    logger.info(
        f"开始建库：uri={settings.rag.milvus_uri}，collection={settings.rag.milvus_collection}，"
        f"模型={settings.rag.embedding_provider}/{settings.rag.embedding_model}，"
        f"drop_old={args.drop}"
    )

    # 建库脚本自己构造实例：只有它需要 drop_old 能力
    vectorstore = build_vectorstore(drop_old=args.drop)
    service = KnowledgeService(vectorstore)

    try:
        stats = service.build(data_dir=args.data_dir, ocr=args.ocr or None)
    except Exception as e:
        logger.error(f"建库失败：{e}")
        return 1

    if stats.chunk_count == 0:
        logger.warning(
            f"未写入任何知识片段。请把条款 PDF 等文档放入："
            f"{Path(stats.data_dir).resolve()}"
        )
        return 1

    print("\n===== 建库结果 =====")
    print(f"素材目录      : {Path(stats.data_dir).resolve()}")
    print(f"解析文件数    : {stats.file_count}")
    print(f"文档对象数    : {stats.document_count}")
    print(f"知识片段数    : {stats.chunk_count}")
    print(f"collection    : {stats.collection}")
    print(f"当前向量总数  : {stats.total_entities}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
