from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class ChatRequest(BaseModel):
    """基础对话请求

    同一个接口既要能接收新的用户消息，也要能接收用户对上一次中断（如方案确认）
    的处理结果，两者二选一。同时传时以 decision 为准（先恢复被中断的执行）。
    """

    thread_id: UUID
    message: str | None = Field(default=None, min_length=1)
    decision: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_input(self) -> "ChatRequest":
        if self.message is None and not self.decision:
            raise ValueError("message 与 decision 至少要提供一个")
        return self
