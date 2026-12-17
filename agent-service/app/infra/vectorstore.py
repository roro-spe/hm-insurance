from langchain_core.embeddings import Embeddings
from langchain_milvus import Milvus

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# 向量库单例：整个应用共用一个 Milvus 客户端，避免每次检索都重建连接
_vectorstore: Milvus | None = None


def get_embeddings() -> Embeddings:
    """创建向量模型。支持 dashscope（阿里云百炼）与 ollama（本地）两种后端。

    注意：向量模型一旦确定并被写入向量库，就不能再更换，否则必须清空重建知识库。
    """
    provider = settings.rag.embedding_provider.strip().lower()

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        logger.info(f"使用 Ollama 向量模型：{settings.rag.embedding_model}")
        return OllamaEmbeddings(
            model=settings.rag.embedding_model,
            base_url=settings.rag.ollama_base_url,
        )

    if provider == "dashscope":
        # DashScopeEmbeddings 会自动读取环境变量 DASHSCOPE_API_KEY
        from langchain_community.embeddings import DashScopeEmbeddings

        logger.info(f"使用 DashScope 向量模型：{settings.rag.embedding_model}")
        return DashScopeEmbeddings(model=settings.rag.embedding_model)

    raise ValueError(f"不支持的向量模型提供方：{settings.rag.embedding_provider}（可选：dashscope / ollama）")


def build_vectorstore(drop_old: bool = False) -> Milvus:
    """创建一个向量库实例。

    Args:
        drop_old: 是否先删除已存在的同名 collection（用于知识库全量重建）。
    """
    return Milvus(
        embedding_function=get_embeddings(),
        collection_name=settings.rag.milvus_collection,
        connection_args={"uri": settings.rag.milvus_uri},
        auto_id=True,          # 主键由 Milvus 自动生成
        drop_old=drop_old,
    )


def get_vectorstore() -> Milvus:
    """获取向量库单例（惰性初始化）。既用于离线建库，也用于在线检索。"""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = build_vectorstore(drop_old=False)
        logger.info(
            f"Milvus 向量库初始化成功 ~✅️ （uri={settings.rag.milvus_uri}，"
            f"collection={settings.rag.milvus_collection}）"
        )
    return _vectorstore


async def close_vectorstore() -> None:
    """释放向量库底层连接。应在应用关闭时调用（未使用时为空操作）。"""
    global _vectorstore
    if _vectorstore is None:
        return
    try:
        client = getattr(_vectorstore, "client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
        logger.info("Milvus 向量库连接已关闭 ~")
    except Exception as e:  # 关闭失败不应阻断应用退出
        logger.warning(f"关闭 Milvus 向量库连接时出现异常：{e}")
    finally:
        _vectorstore = None
