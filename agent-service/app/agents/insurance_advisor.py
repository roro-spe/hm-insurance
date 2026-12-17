from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from app.agents.schemas import InsuranceAgentContext
from app.agents.tools import (
    get_products_candidate,
    query_product_clause,
    query_products_by_name,
    save_insurance_plan,
)
from app.core.config import settings
from app.core.logging import get_logger


logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先查询候选产品，根据用户画像，推荐合适的保险组合，再调用工具保存方案。
  save_insurance_plan 会先把方案交给用户确认，用户确认后才会真正入库，你不需要自己再问一遍“是否保存”。
- 回答保险产品的条款问题时，先确认该产品的 product_id：如果上文已经拿到过，直接用；如果用户只是报了产品名称，必须先调用query_products_by_name查到product_id，绝不能自己猜一个ID。
  拿到product_id后，再调用query_product_clause查询对应产品的保险条款，并根据检索结果回答。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- 回答中的每个事实陈述必须紧跟[source_id]的引用标记。例如：这款产品的等待期为180天。[ref-001]
- 回答要简短、精确，不要长篇大论。
"""


def init_insurance_advisor():
    """初始化保险咨询与推荐子Agent

    注意：作为主Graph的子节点使用，因此声明 checkpointer=True 复用父Graph的
    Checkpointer，而不是自己接收一个 Checkpointer 实例。
    """

    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.chat_model,
        model_provider="deepseek",
        api_key=settings.llm.api_key,       # 显式传入Deepseek API Key
        extra_body={"thinking": {"type": "disabled"}},
    )

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[
            get_products_candidate,
            save_insurance_plan,
            query_products_by_name,
            query_product_clause,
        ],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=True,
        context_schema=InsuranceAgentContext,   # 指定Agent的输入输出 schema,达到约束输入输出的目的
    )
    logger.info("保险顾问子Agent初始化成功~✅️")
    return agent
