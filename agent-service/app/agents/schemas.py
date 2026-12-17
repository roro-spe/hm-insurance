from dataclasses import dataclass
from typing import Annotated, Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问Agent运行时上下文"""

    user_id: int

#在LangChain中，提供了Context 用来向一次 Agent 调用传递外部环境信息，
# 例如当前用户、权限等。它可以传递给tool，并且不会作为工具参数暴露给大模型。
#frozen=True 表示 Context 创建后不能修改，
# 符合运行时上下文只提供外部信息、不保存任务中间状态的定位。


# 路由意图常量：主Graph允许跳转的工作流
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果（模型的结构化输出）"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


# 单条AI消息的引用信息，形如 {"ref-001": {"product_id": 1, "clause_name": "...", ...}}
AdditionalInfo = dict[str, Any]


def merge_additional_info(
    left: dict[str, AdditionalInfo],
    right: dict[str, AdditionalInfo],
) -> dict[str, AdditionalInfo]:
    """按AI消息id合并引用信息的Reducer。

    外层字典的key是AI消息id，value是该消息使用的引用信息。不同轮的AI消息互不覆盖，
    所以必须用Reducer做合并，否则后一轮的引用会把前面所有轮次的引用整体覆盖掉。

    注意：dict.update() 是原地修改、返回值是 None，不能直接 return left.update(right)，
    否则整个字段会被写成 None，引用溯源会静默失效。
    """

    if not left:
        return right
    if not right:
        return left
    left.update(right)
    return left


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态。

    继承 MessagesState，messages 字段自带 add_messages Reducer（追加语义）；
    其余字段没有Reducer，属于"整体覆盖"语义。
    """

    previous_workflow: Intent     # 上一轮对话激活的工作流
    active_workflow: Intent       # 本轮对话激活的工作流
    additional_info: Annotated[   # AI消息id -> 该消息的引用来源信息
        dict[str, AdditionalInfo],
        merge_additional_info,
    ]
