
class ApplicationError(Exception):
    """默认全局业务异常处理基类"""
    status_code: int=500
    code: str = "APPLICATION_ERROR"
    message: str = "服务器内部错误"

class ChatThreadNotFoundError(ApplicationError):
    """会话不存在或不属于当前用户"""
    status_code = 400
    code = "CHAT_THREAD_NOT_FOUND"
    message = "会话不存在或不属于当前用户"