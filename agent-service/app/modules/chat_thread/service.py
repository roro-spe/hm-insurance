from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.exceptions import ChatThreadNotFoundError
from .repository import ChatThreadRepository
from .models import ChatThread
from .schemas import ChatHistoryResponse, ChatMessageResponse

class ChatThreadService:

    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent = agent


    async def add(self, user_id: int , title: str):
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象 映射 到数据库 一条数据
            chat_thread = ChatThread(user_id = user_id, title = title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)

            return chat_thread

    async def list_by_user(self, user_id: int) -> list[ChatThread]:
        return await self.repository.list_by_user(user_id)

    # 根据id和用户id，修改会话标题
    async def rename(
            self,
            thread_id: UUID,
            user_id: int,
            title: str
    ) -> ChatThread:
        async with self.session.begin():
            # 1.根据thread_id和user_id查询，判断是否匹配
            thread = await self.repository.find_owned(thread_id, user_id)
            if thread is None:
                # 为None，说明不存在，或者不属于当前用户，抛出异常
                # raise: 就是指扔出去一个异常，代码会立刻终止，结束运行，把异常扔给调用者
                raise ChatThreadNotFoundError

            # 2.查询后直接修改字段，触发数据库更新
            thread.title = title

            # 3.刷新数据，重新从数据库中查出最新值
            await self.session.flush()
            await self.session.refresh(thread)

        return thread

    async def get_history(
        self,
        thread_id: UUID,
        user_id: int,
    ) -> ChatHistoryResponse:
        """查询指定会话的历史消息"""

        # 1.校验会话归属
        thread = await self.repository.find_owned(thread_id, user_id)
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.读取Agent最新状态，历史消息保存在Checkpointer中
        config = {"configurable": {"thread_id": str(thread_id)}}
        snapshot = await self.agent.aget_state(config)

        # 3.取出引用信息（以AI消息id为key），按每条消息的id对应回去
        additional_infos = snapshot.values.get("additional_info", {}) or {}

        # 4.只保留用户消息和AI消息，过滤工具调用消息
        messages = []
        for message in snapshot.values.get("messages", []):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue

            if message.text:
                messages.append(
                    ChatMessageResponse(
                        role=role,
                        content=message.text,
                        additional_info=additional_infos.get(message.id),
                    )
                )

        # 5.取出未处理完的中断：用户没处理完就关掉页面，下次打开还要能继续确认
        return ChatHistoryResponse(
            thread_id=thread_id,
            messages=messages,
            interrupt=extract_interrupt(snapshot),
        )

    async def delete(
            self,
            thread_id: UUID,
            user_id: int,
    ) -> None:
        async with self.session.begin():
            thread = await self.repository.find_owned(thread_id, user_id)
            if thread is None:
                raise ChatThreadNotFoundError

            # 删除Checkpointer中保存的会话状态
            await self.agent.checkpointer.adelete_thread(str(thread_id))

            await self.repository.delete(thread)


def extract_interrupt(snapshot) -> dict[str, Any] | None:
    """从StateSnapshot里取出第一个未处理的中断值。

    不同LangGraph版本把interrupt放在snapshot.interrupts或snapshot.tasks[*].interrupts，
    两处都探测一下，取到就返回它的value。
    """

    interrupts = None

    if getattr(snapshot, "interrupts", None):
        interrupts = snapshot.interrupts
    elif getattr(snapshot, "tasks", None):
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                interrupts = task.interrupts
                break

    if not interrupts:
        return None

    value = getattr(interrupts[0], "value", interrupts[0])
    return value if isinstance(value, dict) else None

