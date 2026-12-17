"""RAG 模块：模块级初始化向量模型、VectorStore、Pipeline 和 Retriever。

模块第一次被导入时创建这些组件；Python 会缓存已加载的模块，
所以后续无论导入多少次，拿到的都是同一份实例。
应用关闭时调用 close_rag() 释放连接即可。
"""

from langchain_milvus import BM25BuiltInFunction, Milvus

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.vectorstore import get_embeddings
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import ParentChunkRetriever

logger = get_logger(__name__)


# 1.初始化向量模型
# 必须与建库时（scripts/ingest_rag.py）用同一个模型，否则查询向量和库里存的向量
# 不在同一个语义空间，检索结果会整体错乱（维度相同，所以不会报错，非常隐蔽）。
_embeddings = get_embeddings()

# 2.初始化VectorStore
# collection 名、稀疏向量配置也必须与建库时完全一致，否则会静默检索不到数据。
_vector_store = Milvus(
    embedding_function=_embeddings,
    collection_name=settings.rag.milvus_collection,
    builtin_function=BM25BuiltInFunction(
        analyzer_params={"type": "chinese"}
    ),
    vector_field=["dense", "sparse"],
    connection_args={"uri": settings.rag.milvus_uri},
    auto_id=True,
)

# 3.创建模块级Pipeline和Retriever
pipeline = RAGPipeline(_vector_store)
retriever = ParentChunkRetriever(_vector_store)


def close_rag() -> None:
    """关闭RAG组件（同步函数，调用方直接调即可，不要 await）"""
    pipeline.close()
    _vector_store.client.close()


__all__ = ['pipeline', 'retriever', 'close_rag']
