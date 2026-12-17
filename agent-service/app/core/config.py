from pathlib import Path

from pydantic import Field, computed_field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

# 以当前文件为基准，找向上2级的父目录，也就是项目的根目录
APP_ROOT = Path(__file__).resolve().parents[2]

class EnvSettings(BaseSettings):
    """公共settings，配置.env文件位置"""
    model_config = SettingsConfigDict(
        env_file=(APP_ROOT / ".env",),
        env_file_encoding="utf-8",
        extra="ignore",  # settings中未定义的字段被忽略
    )

class AppSettings(EnvSettings):
    """应用相关设置"""
    name: str = Field(alias="APP_NAME")
    host: str = Field(alias="APP_HOST", default="127.0.0.1")
    port: int = Field(alias="APP_PORT", default=8001)
    debug: bool = Field(alias="APP_DEBUG", default=True, description="是否开启FastAPI的DEBUG模式")

class DatabaseSettings(EnvSettings):
    """数据库相关设置"""
    host: str = Field(alias="DB_HOST", default="localhost")
    port: int = Field(alias="DB_PORT", default=5432)
    name: str = Field(alias="DB_NAME", default="insurance")
    user: str = Field(alias="DB_USER", default="insurance")
    password: str = Field(alias="DB_PASSWORD", default="insurance123")
    """数据库连接池相关配置"""
    echo: bool = Field(alias="DB_ECHO", default=False)
    pool_size: int = Field(alias="DB_POOL_SIZE", default=5)
    max_overflow: int = Field(alias="DB_MAX_OVERFLOW", default=10)
    pool_timeout: int = Field(alias="DB_POOL_TIMEOUT", default=30)
    pool_recycle: int = Field(alias="DB_POOL_RECYCLE", default=1800)

    def build_url(self, scheme: str) -> str:
        # 按指定协议拼接连接地址
        return PostgresDsn.build(
            scheme=scheme,
            host=self.host,
            port=self.port,
            username=self.user,
            password=self.password,
            path=self.name,
        ).encoded_string()

    @computed_field
    @property
    def url(self) -> str:
        # 自动拼接URL路径
        return PostgresDsn.build(
            scheme="postgresql+asyncpg",
            host=self.host,
            port=self.port,
            username=self.user,
            password=self.password
        ).encoded_string()

    @computed_field
    @property
    def checkpoint_url(self) -> str:
        # PostgreSQL Checkpointer 使用 psycopg 驱动，走 postgresql 协议与业务库相同
        return self.build_url("postgresql")

class LLMSettings(EnvSettings):
    """模型相关配置"""
    api_key: str = Field(alias="DEEPSEEK_API_KEY")
    chat_model: str = Field(alias="CHAT_MODEL", default="deepseek-v4-flash")

class RAGSettings(EnvSettings):
    """RAG（检索增强生成）相关配置"""

    # 文档解析：MinerU 精准解析模式需要 Token
    mineru_token: str = Field(alias="MINERU_TOKEN", default="")
    # 知识库原始文档目录（相对 APP_ROOT 或绝对路径）
    data_dir: str = Field(alias="RAG_DATA_DIR", default="data/docs")

    # 向量模型：dashscope（阿里云百炼）| ollama（本地）
    embedding_provider: str = Field(alias="EMBEDDING_PROVIDER", default="dashscope")
    embedding_model: str = Field(alias="EMBEDDING_MODEL", default="text-embedding-v4")
    ollama_base_url: str = Field(alias="OLLAMA_BASE_URL", default="http://localhost:11434")

    # 向量库：Milvus
    milvus_uri: str = Field(alias="MILVUS_URI", default="http://localhost:19530")
    milvus_collection: str = Field(alias="MILVUS_COLLECTION", default="insurance_knowledge")
    milvus_host: str = Field(alias="MILVUS_HOST", default="127.0.0.1")
    milvus_port: int = Field(alias="MILVUS_PORT", default=19530)

    # 语义重排模型（由 Milvus 服务端调用阿里云百炼，API Key 配在 Milvus 的 user.yaml 里）
    # 备选：qwen3-rerank（更便宜）、gte-rerank-v2（2026-05-30 下线，不要再用）
    rerank_model: str = Field(alias="RAG_RERANK_MODEL", default="qwen3.7-text-rerank")

    # 切分参数：chunk_size 建议 200~1000，chunk_overlap 取 chunk_size 的 10%~20%
    chunk_size: int = Field(alias="CHUNK_SIZE", default=800)
    chunk_overlap: int = Field(alias="CHUNK_OVERLAP", default=150)

    # 单个父块的字符数上限：超过就按 h3 边界再细分。
    # 按 h1+h2 切时大小极不均，个别小节（如「8.1 重度疾病」挂着一百多个三级小节）
    # 能到 2 万多字符，被召回时会挤爆上下文。设为 0 表示关闭该保护。
    parent_max_chars: int = Field(alias="RAG_PARENT_MAX_CHARS", default=2000)

    # 检索召回数量 k，建议 3~10
    top_k: int = Field(alias="RAG_TOP_K", default=4)

    @property
    def data_path(self) -> Path:
        """知识库文档目录的绝对路径"""
        path = Path(self.data_dir)
        return path if path.is_absolute() else (APP_ROOT / path)
    @computed_field
    @property
    def milvus_url(self) -> str:
        return f"http://{self.milvus_host}:{self.milvus_port}"

class LoggingSettings(EnvSettings):
    """日志相关配置"""
    level: str = Field(alias="LOGGING_LEVEL", default="INFO") # 可选值：DEBUG、INFO、WARNING、ERROR、CRITICAL

class Settings(BaseSettings):
    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

# 项目启动直接初始化
settings = Settings()