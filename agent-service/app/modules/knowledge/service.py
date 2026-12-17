"""知识库业务层：离线建库（加载 → 切分 → 入库）与在线检索。"""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_milvus import Milvus

from app.core.config import settings
from app.core.logging import get_logger
from app.modules.knowledge.loaders import load_dir
from app.modules.knowledge.splitters import split_documents

logger = get_logger(__name__)


@dataclass(frozen=True)
class KnowledgeBuildStats:
    """一次建库的统计结果"""

    data_dir: str
    file_count: int
    document_count: int
    chunk_count: int
    collection: str
    total_entities: int | None = None


class KnowledgeService:
    def __init__(self, vectorstore: Milvus):
        self.vectorstore = vectorstore

    def build(
        self,
        data_dir: str | Path | None = None,
        ocr: bool | None = None,
    ) -> KnowledgeBuildStats:
        """从文档目录构建知识库：加载 -> 切分 -> 写入向量库。

        Args:
            data_dir: 素材目录，默认取配置中的 RAG_DATA_DIR。
            ocr: 是否对扫描件开启 OCR。
        """
        directory = Path(data_dir) if data_dir else settings.rag.data_path

        # 1.加载文档
        documents = load_dir(directory, ocr=ocr)
        if not documents:
            logger.warning("没有可入库的文档，知识库未发生变化")
            return KnowledgeBuildStats(
                data_dir=str(directory),
                file_count=0,
                document_count=0,
                chunk_count=0,
                collection=settings.rag.milvus_collection,
            )

        # 2.切分文档
        chunks = split_documents(documents)

        # 3.写入向量库（写入时会自动调用向量模型完成向量化）
        logger.info(f"正在写入 {len(chunks)} 个知识片段到 Milvus ...")
        self.vectorstore.add_documents(chunks)

        stats = KnowledgeBuildStats(
            data_dir=str(directory),
            file_count=len({d.metadata.get("source") for d in documents}),
            document_count=len(documents),
            chunk_count=len(chunks),
            collection=settings.rag.milvus_collection,
            total_entities=self._count_entities(),
        )
        logger.info(
            f"知识库构建完成 ~✅️ （文件 {stats.file_count} 个 / 片段 {stats.chunk_count} 条 / "
            f"collection 共 {stats.total_entities} 条向量）"
        )
        return stats

    async def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        """按语义相似度检索知识片段。"""
        top_k = k or settings.rag.top_k
        return await self.vectorstore.asimilarity_search(query, k=top_k)

    def _count_entities(self) -> int | None:
        """统计 collection 中的向量条数（失败时返回 None，不影响建库结果）。

        Milvus 是异步落盘的，刚写入的数据要 flush 之后计数才准确。
        """
        try:
            collection = getattr(self.vectorstore, "collection_name", None) or settings.rag.milvus_collection
            client = self.vectorstore.client
            client.flush(collection)
            stats = client.get_collection_stats(collection)
            return int(stats.get("row_count", 0))
        except Exception as e:
            logger.debug(f"统计 collection 向量条数失败：{e}")
            return None
