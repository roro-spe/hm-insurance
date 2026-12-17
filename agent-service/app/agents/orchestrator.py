"""保险顾问主Graph（Orchestrator）。

主Graph只负责两件事：意图识别（route）和工作流编排；具体业务交给各个子Agent或子Graph。
五个业务分支的职责划分：

- chitchat：闲聊（子Graph，带轮次上限）
- recommendation_plan：保险产品咨询、条款问答与方案推荐（子Agent）
- claim：理赔咨询（本章留作作业，暂为占位节点）
- human_handoff：转人工（占位节点）
- fallback：意图无法识别时的兜底（占位节点）
"""

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.chitchat import init_chitchat_agent
from app.agents.insurance_advisor import init_insurance_advisor
from app.agents.intent_router import intent_router
from app.agents.schemas import (
    InsuranceAgentContext,
    InsuranceAgentState,
    Intent,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 一、定义节点
# ---------------------------------------------------------------------------


async def route_node(state: InsuranceAgentState) -> Command[Intent]:
    """意图识别节点：判断本轮消息进入哪个工作流，并把决策写回State"""

    # 1.获取active_workflow，也就是上一轮会话的工作流
    previous_workflow = state.get("active_workflow", "")

    # 2.获取上轮AI回复，作为意图识别的上下文
    previous_ai_message = find_previous_ai_message(state["messages"])

    # 3.拼接上下文
    context = (
        f"上轮对话工作流:{previous_workflow}\n"
        f"上轮对话AI回复:{previous_ai_message}"
    )

    # 4.意图识别
    current_message = state["messages"][-1].content
    result = await intent_router.route(current_message, context)

    # 4.1.返回str，说明命中寒暄规则，直接返回固定回复并结束
    if isinstance(result, str):
        return Command(
            update={
                "messages": [AIMessage(content=result)],
                "previous_workflow": previous_workflow,
                "active_workflow": "chitchat",
            },
            goto=END,
        )

    # 4.2.返回RouteResult，记录上轮工作流、本轮工作流，并跳转到对应工作流
    return Command(
        update={
            "previous_workflow": previous_workflow,
            "active_workflow": result.intent,
        },
        goto=result.intent,
    )


def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage（HumanMessage、ToolMessage等）
        if not isinstance(message, AIMessage):
            continue
        # 跳过只是发起工具调用的中间消息，它们没有给用户看的正文
        if message.tool_calls:
            continue
        # 找到正常AIMessage，返回正文
        if message.text:
            return message.text

    # 没有可用的历史回复
    return ""


# 2.理赔节点（占位，留作作业）
async def claim_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("理赔工作流暂未接入。")]}


# 3.人工节点
async def human_handoff_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("已记录转人工请求，后续可接入人工客服系统。")]}


# 4.fallback节点
async def fallback_node(state: InsuranceAgentState) -> dict:
    return {
        "messages": [
            AIMessage("我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。")
        ]
    }


# ---------------------------------------------------------------------------
# 二、定义主Graph
# ---------------------------------------------------------------------------


def init_insurance_orchestrator(
    checkpointer: AsyncPostgresSaver,
):
    """初始化保险顾问主Graph"""

    builder = StateGraph(
        InsuranceAgentState,
        context_schema=InsuranceAgentContext,
    )
    builder.add_node("route", route_node)
    # 子Graph / 子Agent 也可以直接作为节点使用
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("recommendation_plan", init_insurance_advisor())
    builder.add_node("claim", claim_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "route")
    # route_node 用 Command(goto=...) 动态决定进入哪个分支，所以这里只需要定义出口
    builder.add_edge("chitchat", END)
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)

    logger.info("保险顾问主Graph初始化成功~✅️")
    return builder.compile(checkpointer=checkpointer)
