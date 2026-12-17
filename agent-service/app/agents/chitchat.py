"""闲聊子Graph。

闲聊是与保险业务无关的开放式聊天。这里不直接复用主Graph的节点函数，而是做成
一个独立的子Graph，原因是它需要维护一个主Graph不关心的私有状态：闲聊轮次
chitchat_count。子Graph通过 compile(checkpointer=True) 复用父Graph的
Checkpointer 来持久化自己的私有状态。
"""

from typing import NotRequired

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph

from app.agents.schemas import InsuranceAgentState
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_MESSAGE = """
你是保险智能客服，负责处理与保险业务无关的普通聊天。

要求：
1. 回复友好、自然，最多两句话。
2. 不假装有个人经历、情感、实时信息或外部能力。
3. 不回答医疗、法律、投资等高风险专业建议。
4. 每次回复都自然引导用户回到保险产品、投保或理赔业务。
5. 超出能力范围时，如实说明无法提供。
""".strip()

# 连续闲聊的最大轮次：超过后不再调用模型，改回固定模板
MAX_CHITCHAT_COUNT = 5


class ChitchatState(InsuranceAgentState):
    """闲聊子Agent状态：继承主Graph状态 + 自己的私有计数字段"""

    chitchat_count: NotRequired[int]


class ChitchatAgent:
    """闲聊子Agent"""

    def __init__(self) -> None:
        self.model = init_chat_model(
            model=settings.llm.chat_model,
            model_provider="deepseek",
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
        )

    async def handle_chitchat(self, state: ChitchatState) -> dict:
        """闲聊节点：轮次未超限时交给模型，超限后返回固定模板"""

        count = state.get("chitchat_count", 0)

        # 上一轮不是闲聊，说明是新的闲聊会话，重新开始计数
        if state.get("previous_workflow") != "chitchat":
            count = 0

        logger.info("处理闲聊消息", chitchat_count=count)

        if count >= MAX_CHITCHAT_COUNT:
            # 超过上限，直接回复固定模板，不再消耗模型资源
            return {
                "messages": [
                    AIMessage(
                        "我主要协助处理保险产品、投保和理赔咨询，请告诉我想办理或了解的事项。"
                    )
                ]
            }

        response = await self.model.ainvoke(
            [SystemMessage(content=SYSTEM_MESSAGE), *state["messages"]]
        )
        return {
            "messages": [response],
            "chitchat_count": count + 1,
        }

    def build(self):
        builder = StateGraph(ChitchatState)
        builder.add_node("handle_chitchat", self.handle_chitchat)
        builder.set_entry_point("handle_chitchat")
        builder.set_finish_point("handle_chitchat")

        # 使用父Graph提供的Checkpointer，保存子图私有状态
        return builder.compile(checkpointer=True)


def init_chitchat_agent():
    """初始化闲聊子Agent"""

    return ChitchatAgent().build()
