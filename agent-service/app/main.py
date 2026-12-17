import sys
from contextlib import asynccontextmanager
from app.modules.chat.router import router as chat_router
from app.agents.orchestrator import init_insurance_orchestrator
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
import uvicorn
from app.infra.checkpointer import close_checkpointer, init_checkpointer
from app.infra.vectorstore import close_vectorstore
from app.modules.chat_thread.router import router as chat_thread_router
from app.modules.product.router import router as product_router
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.core.exceptions import ApplicationError
# 初始化日志系统
configure_logging(settings.logging.level)
logger = get_logger(__name__)

# Checkpointer 和底层连接池的生命周期交给 FastAPI 管理
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")

    from app.infra.database import check_database, close_database
    from app.rag import close_rag  # 导入模块就会初始化 RAG 组件
    try:
        # 1.检查业务数据库连接
        await check_database()
        # 2.初始化Checkpointer
        checkpointer = await init_checkpointer()
        # 3.初始化保险顾问主Graph（Orchestrator）
        #    对话接口以主Graph为入口，再由主Graph把请求路由给各个业务子Agent
        app.state.agent = init_insurance_orchestrator(checkpointer)
        yield
    finally:
        logger.info("应用关闭中... ")
        # 按资源创建顺序的逆序释放，数据库连接池放到最后关
        # 1.关闭RAG资源（Milvus向量库连接 + MinerU客户端）
        #    注意：close_rag 是同步函数，不能 await，否则报 TypeError
        close_rag()
        # 2.关闭LangChain知识库的向量库连接（未使用时为空操作）
        await close_vectorstore()
        # 3.关闭Checkpointer连接池
        await close_checkpointer()
        # 4.关闭SQLAlchemy连接池
        await close_database()

app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)
# 注册路由
app.include_router(product_router)
app.include_router(chat_thread_router)
app.include_router(chat_router)

@app.exception_handler(ApplicationError)
async def handle_application_error(
    request: Request,
    exc: ApplicationError, # 捕获到的异常（这里用自定义异常基类捕获，所有业务异常都会匹配到）
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, # 异常中自带status
        content={
            "code": exc.code,        # 异常中自带code
            "message": exc.message,  # 异常中自带message
        },
    )







if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        # Windows 下 psycopg 需要 SelectorEventLoop，否则会报 ProactorEventLoop 错误
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )