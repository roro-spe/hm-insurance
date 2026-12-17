from datetime import datetime
from uuid import UUID
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class ChatThreadCreate(BaseModel):
    """创建会话请求、重命名会话请求"""

    title: str = Field(default="新会话", min_length=1, max_length=200)
    #pydantic先校验数据，再赋值给字段
    @field_validator("title", mode="before")
    @classmethod        # 类方法
    def normalize_title(cls, value: str) -> str:
        return value.strip()


class ChatThreadResponse(BaseModel):
    """会话响应"""

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

class ChatMessageResponse(BaseModel):
    """历史消息"""

    role: Literal["user", "assistant"]
    content: str
    # AI消息的引用来源信息（条款溯源），形如 {"ref-001": {...}}，以AI消息id为外层key存储
    additional_info: dict[str, Any] | None = None


class ChatHistoryResponse(BaseModel):
    """会话历史响应"""

    thread_id: UUID
    messages: list[ChatMessageResponse]
    # 未处理完的中断（如方案确认弹框），刷新页面后要能恢复，否则中断会永远挂起
    interrupt: dict[str, Any] | None = None