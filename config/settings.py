"""
全局配置管理
使用 pydantic-settings 从 .env 文件和环境变量读取配置
"""
import secrets
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator, model_validator
from typing import Literal, List
import os


class Settings(BaseSettings):
    # ==================== 应用配置 ====================
    APP_NAME: str = "企业知识库 RAG-Agent 系统"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # ==================== CORS ====================
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    # ==================== 数据库 ====================
    DB_HOST: str = "localhost"
    DB_PORT: int = 3306
    DB_USER: str = "root"
    DB_PASSWORD: str = "root"
    DB_NAME: str = "rag_agent"
    DB_POOL_SIZE: int = 20
    DB_POOL_OVERFLOW: int = 10
    SQLITE_URL: str = ""  # 非空时直接用作数据库 URL（集成测试用 SQLite）

    @property
    def DATABASE_URL(self) -> str:
        if self.SQLITE_URL:
            return self.SQLITE_URL
        return (
            f"mysql+aiomysql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}?charset=utf8mb4"
        )

    # ==================== Redis ====================
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str = ""
    REDIS_CACHE_TTL: int = 3600
    REDIS_AGENT_TTL: int = 86400  # Agent 会话过期时间（秒），默认 24 小时

    @property
    def REDIS_URL(self) -> str:
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ==================== JWT ====================
    JWT_SECRET: str = Field(
        default="",
        description="JWT 签名密钥，生产环境请通过环境变量设置固定值",
    )
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 15     # Access Token：15 分钟
    JWT_REFRESH_EXPIRE_DAYS: int = 7  # Refresh Token：7 天

    # ==================== 速率限制 ====================
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 60     # 每分钟最大请求数（全局）
    RATE_LIMIT_AUTH_REQUESTS: int = 5  # 登录/注册每分钟最大请求数

    # ==================== LLM 配置 ====================
    LLM_PROVIDER: Literal["openai", "ollama", "deepseek"] = "ollama"
    LLM_MODEL: str = "qwen2.5:7b"
    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: str = "ollama"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048
    LLM_REQUEST_TIMEOUT: int = 120  # LLM 请求超时（秒）

    # Embedding 模型
    EMBEDDING_MODEL: str = "bge-m3"
    EMBEDDING_DIMENSION: int = 1024
    EMBEDDING_BATCH_SIZE: int = 8   # 批量嵌入并发数
    EMBEDDING_BASE_URL: str = "http://localhost:11434"  # Embedding 服务地址（独立于 LLM）
    EMBEDDING_API_KEY: str = "ollama"  # Embedding API Key

    # ==================== 向量数据库 (Qdrant) ====================
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "enterprise_knowledge"
    QDRANT_PATH: str = "./qdrant_data_new"

    # ==================== RAG 参数 ====================
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.3
    RAG_CHUNK_SIZE: int = 500
    RAG_CHUNK_OVERLAP: int = 50

    # ==================== 文件上传 ====================
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: set = {".pdf", ".docx", ".txt", ".md", ".pptx"}

    # ==================== Agent 配置 ====================
    AGENT_MAX_ITERATIONS: int = 5

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @model_validator(mode="after")
    def ensure_jwt_secret(self):
        """仅当 .env 未设置 JWT_SECRET 时才自动生成随机密钥"""
        if not self.JWT_SECRET:
            object.__setattr__(self, "JWT_SECRET", secrets.token_urlsafe(32))
        return self

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }


settings = Settings()
