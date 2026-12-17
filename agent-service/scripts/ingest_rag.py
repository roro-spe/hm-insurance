"""离线构建保险 RAG 知识库（Day09：父子块 + 混合检索）。

逐个保险产品执行：MinerU 解析条款 PDF -> 大模型整理 Markdown -> 按标题切父块 /
递归切子块 -> 子块写入 Milvus（负责检索），父块写入 PostgreSQL（负责完整上下文）。

在 agent-service 目录下执行：
    uv run python scripts/ingest_rag.py                  # 重建全部产品
    uv run python scripts/ingest_rag.py --product-id 1   # 只重建指定产品
    uv run python scripts/ingest_rag.py --limit 3        # 只重建前 N 个产品

前置条件：Milvus / PostgreSQL 已启动（deploy/docker-compose.yml），.env 中已配置
MINERU_TOKEN、DASHSCOPE_API_KEY、MILVUS_URI、DB_*。

注意：单个产品的条款解析 + 大模型整理约需 1~3 分钟，12 个产品整体约 15~25 分钟。
"""

import argparse
import asyncio
import sys
from pathlib import Path

# 支持以 `python scripts/ingest_rag.py` 方式直接运行（否则 sys.path 中不含项目根目录）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_milvus import BM25BuiltInFunction, Milvus  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.infra.database import AsyncSessionFactory, close_database  # noqa: E402
from app.infra.vectorstore import get_embeddings  # noqa: E402
from app.modules.product.service import ProductService  # noqa: E402
from app.rag.pipeline import RAGPipeline  # noqa: E402

logger = get_logger("ingest_rag")

# 保险条款 PDF 所在目录，与 RAGPipeline 的实际读取路径保持一致
KB_DIR = settings.rag.data_path
# 一次取多少条产品：list_products 是分页接口，取大一点可以少翻几页
PAGE_SIZE = 100


def create_embedding_model():
    """初始化向量模型（EmbeddingModel）。

    与在线检索（app/rag/__init__.py）共用同一个工厂，
    保证建库和检索用的是同一个向量模型，不会出现语义空间错配。
    """
    return get_embeddings()


def create_vector_store(embedding_model) -> Milvus:
    """初始化 Milvus VectorStore，Collection 不存在时会自动创建。

    注意：必须与在线检索（app/rag/__init__.py）保持完全一致的
    collection 名、稀疏向量函数和向量字段配置。
    """
    logger.info(f"向量库：{settings.rag.milvus_uri} / {settings.rag.milvus_collection}")
    return Milvus(
        embedding_function=embedding_model,
        collection_name=settings.rag.milvus_collection,
        # 稀疏向量由 Milvus 内置 BM25 函数生成，中文要指定 chinese 分词
        builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_uri},
        auto_id=True,
    )


async def find_all_products() -> list:
    """查询所有保险产品。

    list_products 是分页接口（默认 page_size=6），这里循环取完所有页。
    """
    products: list = []
    page = 1
    async with AsyncSessionFactory() as session:
        service = ProductService(session)
        while True:
            result = await service.list_products(page=page, page_size=PAGE_SIZE)
            products.extend(result.items)
            logger.info(f"查询产品：第 {page} 页，累计 {len(products)}/{result.total}")
            # 本页为空 或 已取满总数，就不再翻页
            if not result.items or len(products) >= result.total:
                break
            page += 1
    return products


def filter_existing_clause(products: list) -> tuple[list, list]:
    """开工前先检查条款文件是否齐全，缺文件的直接跳过。"""
    ready, missing = [], []
    for product in products:
        if (KB_DIR / product.clause_name).is_file():
            ready.append(product)
        else:
            missing.append(product)
    for product in missing:
        logger.error(
            f"条款文件不存在，跳过：{product.name}",
            product_id=product.id,
            clause_name=product.clause_name,
            expect_path=str(KB_DIR / product.clause_name),
        )
    return ready, missing


async def main() -> int:
    parser = argparse.ArgumentParser(description="构建保险 RAG 知识库（Day09）")
    parser.add_argument("--product-id", type=int, default=None, help="只重建指定产品 ID")
    parser.add_argument("--limit", type=int, default=None, help="最多处理前 N 个产品")
    args = parser.parse_args()

    configure_logging(settings.logging.level)

    # 1.初始化 EmbeddingModel 和 VectorStore
    embedding_model = create_embedding_model()
    vector_store = create_vector_store(embedding_model)

    # 2.初始化 Pipeline（MinerU、大模型、切分器都在里面）
    pipeline = RAGPipeline(vector_store)

    failed: list[tuple[int, str]] = []
    try:
        # 3.查询所有产品
        products = await find_all_products()
        if args.product_id is not None:
            products = [p for p in products if p.id == args.product_id]
        if args.limit is not None:
            products = products[: args.limit]
        if not products:
            logger.warning("没有需要处理的产品，退出")
            return 1

        products, missing = filter_existing_clause(products)
        if not products:
            logger.error("所有产品的条款文件都缺失，退出")
            return 1

        logger.info("开始构建RAG知识库", product_count=len(products))

        # 4.逐个产品构建知识库
        for index, product in enumerate(products, start=1):
            logger.info(
                "开始处理保险产品",
                progress=f"{index}/{len(products)}",
                product_id=product.id,
                product_name=product.name,
            )
            try:
                await pipeline.ingest(product)
            except Exception as exc:
                # 单个产品失败不影响其它产品，最后统一汇总
                logger.error(
                    f"产品处理失败：{product.name}",
                    product_id=product.id,
                    error=f"{type(exc).__name__}: {exc}",
                )
                failed.append((product.id, product.name))

        logger.info(
            "RAG知识库构建完成",
            product_count=len(products),
            failed_count=len(failed),
            missing_clause_count=len(missing),
        )
    finally:
        # 5.释放资源
        pipeline.close()
        vector_store.client.close()
        await close_database()

    if failed:
        print("\n===== 以下产品构建失败 =====")
        for product_id, name in failed:
            print(f"  product_id={product_id} {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
