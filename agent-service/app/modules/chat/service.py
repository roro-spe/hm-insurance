"""对话服务：把 LangGraph 的事件流转成前端可直接消费的 SSE 事件。

为什么不用官方的 stream.messages / stream.subgraphs 投影？

- `stream.messages` 只能读到根Graph（主Graph）自己产生的消息；保险顾问、闲聊这些
  业务回复都在子Graph里，读不到（Day11 数据流处理"方案一"要解决的正是这个问题）。
- 官方方案需要用 `aiostream.merge` 把两个 `async for` 合进同一个事件循环（分开写会
  互相抢事件），而且再叠加 custom 事件会更绕。

因此这里采用推荐方案：不使用官方投影，直接遍历 v3 协议的原始事件，按 `method`
自行分发。这样主Graph和所有子Graph的事件都能统一处理，消息、引用、中断各走各的分支。

原始事件的结构（关键字段）：

    {
        "type": "event",
        "method": "messages" | "custom" | "values" | ...,
        "params": {
            "namespace": [...],          # 事件来自哪个子图，根Graph为空列表
            "timestamp": 1787117130112,
            "data": (...),               # messages 事件是 tuple：(payload, metadata)
            "interrupts": (...),         # 仅在中断时出现
        },
    }
"""

from collections.abc import AsyncIterator
from typing import Any

from fastapi.sse import ServerSentEvent
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import AdditionalInfo, InsuranceAgentContext
from app.core.exceptions import ChatThreadNotFoundError
from app.core.logging import get_logger
from app.modules.chat.schemas import ChatRequest
from app.modules.chat_thread.repository import ChatThreadRepository

logger = get_logger(__name__)


class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def stream_chat(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.校验通过后，调用Agent

        # 2.1.准备Agent输入：新消息走 messages，中断恢复走 Command(resume=...)
        _input: Any
        if request.decision is not None:
            _input = Command(resume=request.decision)
        else:
            _input = {"messages": [HumanMessage(content=request.message)]}

        config = {"configurable": {"thread_id": str(request.thread_id)}}
        context = InsuranceAgentContext(user_id=user_id)

        # 2.2.使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config,
            context=context,
            version="v3",
            transformers=[CustomTransformer],
        )

        # 2.2.1.记录本轮AI消息id和引用信息，流结束后再写回State持久化
        final_message_id: str | None = None
        additional_info: AdditionalInfo = {}

        async for event in stream:
            method = event.get("method")

            # 2.3.消息增量：主Graph、子Graph统一处理
            if method == "messages":
                payload = _first_payload(event)
                if isinstance(payload, BaseMessage):
                    # 节点直接返回完整消息（没有走模型逐字输出），例如各地占位节点
                    text = payload.text
                    if text:
                        yield ServerSentEvent(data=text, event="message")
                elif isinstance(payload, dict):
                    # 消息的第一个片段会带上Message的id，用于把引用信息对到这条消息上
                    message_id = payload.get("id") or payload.get("message_id")
                    if payload.get("event") == "message-start" and message_id:
                        final_message_id = message_id
                    text = _delta_text(payload)
                    if text:
                        yield ServerSentEvent(data=text, event="message")

            # 2.4.自定义事件：条款引用溯源（由工具内的 get_stream_writer 发出）
            elif method == "custom":
                data = event.get("params", {}).get("data")
                if isinstance(data, dict) and data.get("type") == "additional_info":
                    additional_info = dict(data.get("data") or {})
                    yield ServerSentEvent(data=additional_info, event="additional_info")

        # 2.5.中断事件：如保存方案前的用户确认，交给前端弹确认框
        interrupts = await stream.interrupts()
        for item in interrupts:
            yield ServerSentEvent(data=getattr(item, "value", item), event="interrupt")

        # 2.6.把引用信息写回State，否则刷新页面后引用来源会丢失
        #     （custom事件不会自动进入State，必须手动持久化）
        if additional_info:
            await self._persist_additional_info(
                config,
                final_message_id,
                additional_info,
            )

        # 2.7.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")

    async def _persist_additional_info(
        self,
        config: dict,
        message_id: str | None,
        additional_info: AdditionalInfo,
    ) -> None:
        """把本轮引用信息按AI消息id写回State。

        采用"尽力而为"策略：引用信息属于增强功能，写失败不能影响已经吐给前端的回答。
        """

        # 兜底：极端情况下没拿到 message-start（例如模型无输出），从State里取最近一条AI消息
        if not message_id:
            message_id = await self._last_ai_message_id(config)
        if not message_id:
            logger.warning("未取到AI消息id，本轮引用信息无法持久化")
            return

        try:
            await self.agent.aupdate_state(
                config,
                {"additional_info": {message_id: additional_info}},
            )
        except Exception:
            logger.exception("引用信息写回State失败")

    async def _last_ai_message_id(self, config: dict) -> str | None:
        """从最新State快照里找最近一条AI消息的id"""

        try:
            snapshot = await self.agent.aget_state(config)
        except Exception:
            logger.exception("读取State快照失败")
            return None

        from langchain_core.messages import AIMessage

        for message in reversed(snapshot.values.get("messages", [])):
            if isinstance(message, AIMessage) and message.id:
                return message.id
        return None


def _first_payload(event: dict) -> Any:
    """取 messages 事件里的第一个元素。

    形如 `(payload, metadata)`：payload 可能是内容块事件字典，也可能是完整消息。
    """

    data = event.get("params", {}).get("data")
    if isinstance(data, (tuple, list)) and data:
        return data[0]
    return None


def _delta_text(payload: dict) -> str:
    """从内容块事件里取出文本增量，非文本块（如思考过程）返回空串"""

    delta = payload.get("delta")
    if not isinstance(delta, dict):
        return ""

    # 只取正文文本块，忽略 reasoning 等其它类型的增量
    delta_type = delta.get("type")
    if delta_type not in (None, "text-delta", "text"):
        return ""

    text = delta.get("text")
    return text if isinstance(text, str) else ""
