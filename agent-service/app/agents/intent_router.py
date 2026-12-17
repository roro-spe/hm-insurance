"""意图识别工具：判断用户这一轮消息应该交给哪个工作流。

采用"规则优先 + 模型兜底 + 异常降级"三级策略：
1. 寒暄类消息用正则直接命中，返回固定回复，完全不消耗模型资源；
2. 非寒暄消息交给模型做结构化输出；
3. 模型调用异常（网络故障、超时等）时降级为 fallback，保证对话不中断。
"""

import re
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.schemas import RouteResult
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是保险商城智能客服的意图识别节点，请判断用户消息应该交给哪个工作流。

intent只能从以下选项中选择：
- recommendation_plan：保险产品咨询、产品条款、保险推荐、方案管理和投保咨询
- claim：报案、理赔责任、理赔材料、理赔流程和理赔进度
- human_handoff：投诉、高风险问题或用户明确要求人工服务
- chitchat：与保险业务无关的普通聊天
- fallback：无法判断用户意图

注意：
- 只要消息里出现了保险业务诉求，就必须走对应业务工作流，不能因为语气寒暄就判定为 chitchat。
- 用户明确说"转人工""找客服""投诉"时，一律选 human_handoff。
""".strip()


class IntentRouter:
    """意图识别器"""

    def __init__(self) -> None:
        model = init_chat_model(
            model=settings.llm.chat_model,
            model_provider="deepseek",
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
        )
        # 用结构化输出约束模型，直接拿到 RouteResult，而不是自己去解析JSON
        self.model = model.with_structured_output(RouteResult)

    async def route(
        self,
        message: str,
        context: str,
    ) -> RouteResult | str:
        """识别意图。

        Returns:
            - 命中寒暄规则时返回固定回复（str）
            - 其余情况返回 RouteResult，正常情况 fallback 也只出现在 RouteResult 里
        """

        # 1.简单寒暄优先使用规则处理，不走模型
        social_intent = match_social_intent(message)
        if social_intent:
            logger.info("命中寒暄规则，直接返回固定回复", social_intent=social_intent)
            return response_by_social_intent(social_intent)

        # 2.非寒暄消息，交给模型识别
        try:
            result = await self.model.ainvoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"历史对话信息：{context}\n用户本轮消息：{message}\n"
                    ),
                ]
            )
            logger.info("模型意图识别完成", route_result=result)
            return result
        except Exception:
            # 模型故障不能影响对话主流程，降级为 fallback
            logger.exception("模型意图识别失败")
            return RouteResult(
                intent="fallback",
                reason="模型意图识别失败",
            )


# ---------------------------------------------------------------------------
# 基于规则的寒暄识别
# ---------------------------------------------------------------------------

# 寒暄类型枚举
SocialIntent = Literal["greeting", "thanks", "goodbye"]

# 寒暄的匹配规则（fullmatch 全匹配，避免"你好，我要理赔"被误判成寒暄）
# 尾部统一允许语气助词，否则"谢谢啦""好呀"这种口语说法会漏掉
SOCIAL_PATTERNS = {
    "greeting": (
        r"(你|您)?好(呀|啊|哦|啦|了|的)?",
        r"嗨",
        r"哈喽",
        r"hello",
        r"hi",
        r"在吗",
    ),
    "thanks": (
        r"谢谢(你|您)?(啦|了|哈|呀|啊)?",
        r"多谢(你|您)?(啦|了|哈|呀|啊)?",
        r"感谢(你|您)?(啦|了|哈|呀|啊)?",
        r"辛苦了",
    ),
    "goodbye": (
        r"再见(啦|了|哦|呀)?",
        r"拜拜(啦|了|哦)?",
        r"先这样(吧|了)?",
        r"没事了",
    ),
}

# 寒暄的固定回复
SOCIAL_RESPONSES = {
    "greeting": "您好，我是您的保险顾问，可以帮您咨询产品、推荐方案或办理理赔。",
    "thanks": "不客气，后续有保险问题可以随时问我。",
    "goodbye": "好的，后续需要帮助时随时联系我。",
}


def normalize_message(message: str) -> str:
    """格式化消息，去掉空白、标点和语气符号，统一转小写"""

    return re.sub(r"[\s，。！？、,.!?~～]", "", message).lower()


def match_social_intent(message: str) -> SocialIntent | None:
    """基于规则匹配寒暄意图，未命中返回 None"""

    normalized = normalize_message(message)
    if not normalized:
        # 纯标点/空白，不认为命中任何规则，交给模型（模型大概率给 fallback）
        return None

    for intent, patterns in SOCIAL_PATTERNS.items():
        if any(re.fullmatch(pattern, normalized) for pattern in patterns):
            return intent
    return None


def response_by_social_intent(intent: SocialIntent) -> str:
    """根据规则识别出的意图返回固定回复"""

    return SOCIAL_RESPONSES[intent]


intent_router = IntentRouter()
