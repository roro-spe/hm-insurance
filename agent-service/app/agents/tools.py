import json
from decimal import Decimal

from langchain.tools import ToolRuntime, tool
from fastapi.encoders import jsonable_encoder
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from app.agents.schemas import InsuranceAgentContext
from app.infra.vectorstore import get_vectorstore
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.infra.database import AsyncSessionFactory
from app.modules.knowledge.service import KnowledgeService
from app.modules.product.models import Product
from app.modules.product.service import ProductService

@tool
async def retrieve_docs(query: str) -> str:
    """
    检索保险知识库，获取与问题相关的条款片段。

    当用户询问保险条款、保障责任、免责条款、理赔条件、投保规则、等待期、免赔额等
    知识性内容时使用。回答必须依据检索到的原文，检索不到就如实说明，不要编造。

    Args:
        query: 用于检索的关键词或问题，尽量包含险种、条款名称等关键信息。
    """
    # 1.获取向量库单例（惰性初始化，首次调用时才建立连接）
    vectorstore = get_vectorstore()
    # 2.语义检索最相关的知识片段
    documents = await KnowledgeService(vectorstore).retrieve(query)
    if not documents:
        return "知识库中未检索到相关内容。"

    # 3.整理成带来源的文本返回给模型，便于回答时引用出处
    parts: list[str] = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "未知来源")
        header = document.metadata.get("header_path") or ""
        parts.append(f"【片段{index}】来源：{source} {header}\n{document.page_content}")
    return "\n\n".join(parts)

@tool
async def get_products_candidate(
        categories: list[str],
        premium_min: Decimal | None = None,
        limit_per_category: int = 5
):
    """
        根据险种和保费条件查询可用于推荐的候选保险产品。当用户咨询具体保险产品或需要保险产品推荐时使用。

        Args:
            categories: 产品分类列表，可选值为 medical、critical_illness、life、accident。
            premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
            limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
        """
    async with AsyncSessionFactory() as session:
        # 1.创建产品服务
        service = ProductService(session)
        # 2.根据险种和保费条件查询产品，返回产品列表
        products: list[Product] = await service.list_candidates(
            categories=categories,
            premium_min=premium_min,
            limit_per_category=limit_per_category
        )
        # 3.返回产品列表给AI,并且转换为JSON可序列化格式
        return jsonable_encoder(products)

@tool
async def save_insurance_plan(
    plan: InsurancePlanCreate,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> dict[str, str]:
    """
    保存当前用户的保险推荐方案。
    当你查询完候选产品后，根据用户画像、候选产品生成保险组合方案，调用本工具。
    本工具会先暂停并把方案交给用户确认，用户确认后才真正写入数据库，
    所以调用前不需要再额外询问用户"是否保存"。

    Args:
        plan: 待保存的保险推荐方案。
    """

    # 1.中断执行，把方案发给用户确认（有业务影响的操作不能只凭模型判断直接落库）
    decision = interrupt(
        {
            "plan": plan.model_dump(mode="json"),
            "confirm_info": "是否确认保存这份保险推荐方案？",
            "action": ["approve", "reject"],
        }
    )

    # 2.用户拒绝，则不再向下执行（此处不落库，工具直接把结果告诉模型）
    if not isinstance(decision, dict) or decision.get("action") != "approve":
        reason = decision.get("reject_reason") if isinstance(decision, dict) else None
        return {"message": f"用户取消保存保险方案, 原因:{reason or '未说明'}"}

    # 3.用户确认，写入数据库
    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        plan_id = await service.create_plan(
            user_id=runtime.context.user_id,
            data=plan,
        )

    return {
        "plan_id": str(plan_id),
        "message": "保险方案保存成功",
    }


@tool
async def query_product_clause(
        query: str,
        k: int,
        product_id: int,
) -> str:
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        k: 返回的文档数量。
        product_id: 保险产品ID。
    """
    from app.rag import retriever

    chunks = await retriever.retrieve(query, k, product_id)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把sources写到自定义事件中，供前端做引用溯源
    # （Tool 的返回值只给 LLM 看，进不了前端的 SSE 流，所以走 custom 事件单独发）
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)


@tool
async def query_products_by_name(
        keyword: str,
        limit: int = 10,
) -> str:
    """按产品名称（或条款文件名）模糊查询保险产品，用来拿到 product_id。

    当用户提到某个具体的保险产品名称，而你手上没有它的产品ID时，先用本工具查出
    产品ID，再调用 query_product_clause 查询该产品的条款。不要凭猜测填写产品ID。

    Args:
        keyword: 产品名称或条款名称中的关键词，例如“达尔文12号”。
        limit: 最多返回的产品数量，默认10。
    """
    async with AsyncSessionFactory() as session:
        service = ProductService(session)
        products = await service.search_products_by_name(keyword, limit)

    if not products:
        return f"没有查询到名称包含「{keyword}」的保险产品，请向用户确认产品名称。"

    return json.dumps(
        [
            {
                "product_id": product.id,
                "name": product.name,
                "category": product.category,
                "insurer": product.insurer,
                "clause_name": product.clause_name,
            }
            for product in products
        ],
        ensure_ascii=False,
    )