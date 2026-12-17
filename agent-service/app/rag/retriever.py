from langchain_core.documents import Document
from langchain_milvus import Milvus
from pymilvus import Function, FunctionType, MilvusException

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository

logger = get_logger(__name__)

# 外部重排模型不可用时的报错特征（DashScope 未开通该模型 / key 无权限 / 服务端配置缺失）
_RERANK_UNAVAILABLE_MARKS = ("Model.AccessDenied", "403 Forbidden")


def create_reranker(query: str) -> Function:
    """milvus的reranker function，这里采用ali的重排模型。

    模型默认选用 qwen3.7-text-rerank（可用环境变量 RAG_RERANK_MODEL 覆盖）：
    - gte-rerank 系列将于 2026-05-30 下线，官方推荐迁移到 qwen3 系列；
    - 相较 qwen3-rerank，qwen3.7-text-rerank 在通用/Web 检索、指令遵循、Agentic 检索上均有提升
      （websearch 评测相对提升约 35%），支持 201 种语种，单条最大 30000 token。

    注意：这里只声明「用哪个模型」，真正发起调用的是 Milvus 服务端，
    因此 API Key 必须配置在 Milvus 的 user.yaml（credential.dashscope_apikey）
    或服务端环境变量 MILVUS_DASHSCOPE_API_KEY，改本项目 .env 是无效的。
    """
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": settings.rag.rerank_model,
            "queries": [query],
            "max_client_batch_size": 5,
        },
    )


def create_rrf_ranker() -> Function:
    """Milvus 服务端内置的 RRF 融合重排。

    纯服务端计算，不依赖任何外部模型，因此没有权限/网络问题，
    用作外部重排模型不可用时的降级方案。
    """
    return Function(
        name="rrf",
        input_field_names=[],
        function_type=FunctionType.RERANK,
        params={"reranker": "rrf", "k": 60},
    )


class ParentChunkRetriever:

    def __init__(self, vector_store: Milvus):
        self.vector_store = vector_store
        # 外部重排模型是否可用：一旦探测到不可用，本进程内不再重试，直接走 RRF
        self._model_rerank_available = True
        logger.info("RAG Retriever 初始化完成✅️")

    async def retrieve(self, query: str, k: int, product_id: int) -> list[ParentChunk]:
        # 1.在指定产品内混合检索并重排，得到子块
        child_chunks = await self._search(query, k, product_id)

        # 2.提取parent_id，并按照召回顺序去重
        #    metadata 里可能没有 parent_id（历史数据/其它来源写入的文档），用 get 兜底
        parent_ids = list(
            dict.fromkeys(  # 用dict.fromkeys对parent_id滤重
                parent_id
                for child in child_chunks
                if (parent_id := child.metadata.get("parent_id"))
            )
        )
        if not parent_ids:
            return []

        # 3.根据parent_id批量查询父块
        async with AsyncSessionFactory() as session:
            repository = ParentChunkRepository(session)
            parent_chunks = await repository.list_by_ids(parent_ids)

        # 4.按照子块召回顺序组装父文档

        # 4.1.先组装dict[parent_id, parent_chunk]
        parent_chunk_map = {
            str(parent.id): parent
            for parent in parent_chunks
        }
        # 4.2.按照召回的parent_ids顺序遍历，再到dict中拿到parent
        #     父块查不到（Milvus 与 PostgreSQL 数据不同步）时跳过，不要让 KeyError 冒到接口层
        missing_ids = [
            parent_id for parent_id in parent_ids
            if parent_id not in parent_chunk_map
        ]
        if missing_ids:
            logger.warning(
                f"{len(missing_ids)} 个父块在数据库中不存在，已跳过",
                missing_parent_ids=missing_ids[:5],
            )
        return [
            parent_chunk_map[parent_id]  # 推导式的结果
            for parent_id in parent_ids  # 推导式数据来源
            if parent_id in parent_chunk_map
        ]

    async def _search(self, query: str, k: int, product_id: int) -> list[Document]:
        """在指定产品内做混合检索 + 重排，返回子块。

        优先用外部重排模型；若该模型不可用（权限/配置问题），
        本进程内自动降级为 Milvus 内置 RRF，保证检索功能不被完全阻断。
        """
        common = {
            "query": query,
            "k": k,
            "fetch_k": 10,
            # product_id 来自工具入参，这里强制转 int 再拼接，避免表达式里混入非法内容
            "expr": f"product_id == {int(product_id)}",
        }

        # 1.优先使用外部重排模型（语义重排效果更好）
        if self._model_rerank_available:
            try:
                return await self.vector_store.asimilarity_search(
                    **common,
                    reranker=create_reranker(query),
                )
            except MilvusException as exc:
                # 只有明确的「重排模型不可用」才降级；其它异常照常抛出，避免掩盖真实问题
                if not any(mark in str(exc) for mark in _RERANK_UNAVAILABLE_MARKS):
                    raise
                self._model_rerank_available = False
                logger.warning(
                    f"外部重排模型（ali / {settings.rag.rerank_model}）不可用，"
                    "本次及后续检索自动降级为 Milvus 内置 RRF 重排。"
                    "如需恢复语义重排，请在阿里云百炼确认该模型已授权、且 Milvus user.yaml 中的 "
                    "dashscope_apikey 有权限调用后重启 Milvus。",
                    error=str(exc)[:200],
                )

        # 2.降级：使用 Milvus 内置 RRF（不需要外部模型）
        return await self.vector_store.asimilarity_search(
            **common,
            reranker=create_rrf_ranker(),
        )
