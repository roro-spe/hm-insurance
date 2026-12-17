from fastapi import APIRouter, Depends, Header
from starlette.requests import Request
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Annotated
from app.infra.database import get_session
from .service import ChatService, ChatRequest
from fastapi.sse import EventSourceResponse, ServerSentEvent
router = APIRouter(prefix="/api/v1/chat", tags=["与AI对话接口"])

def get_chat_service(request:Request,session:AsyncSession=Depends(get_session)):
    """
    get_chat_service() 负责从 app.state 获取应用启动时创建的 Agent，
    并与数据库 Session 一起注入 ChatService
    这样 Router 不需要知道 Agent 保存在哪里，只负责接收请求和调用 Service。
    """

    # 创建ChatService
    agent = request.app.state.agent
    return ChatService(session, agent)

@router.post("",response_class=EventSourceResponse)     #响应类型为EventSourceResponse
async def chat(
        request:ChatRequest,
        user_id:Annotated[int, Header(alias="X-User-Id")],
        service: ChatService=Depends(get_chat_service)
):
    # Generator, 用yield不断生成内容，形成动态列表
    async for sse in service.stream_chat(user_id, request):
        yield sse