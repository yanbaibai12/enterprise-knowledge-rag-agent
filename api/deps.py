"""
API 依赖注入 — 共享实例 & 鉴权 & RBAC
"""
import logging
from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from utils.jwt_utils import decode_token
from config.settings import settings
from core.vector_store import VectorStoreManager
from core.rag_engine import RAGEngine
from core.agent_engine import AgentEngine

logger = logging.getLogger(__name__)

# ==================== 数据库 ====================

engine = create_async_engine(
    settings.DATABASE_URL,
    **(dict(
        pool_size=settings.DB_POOL_SIZE, 
        max_overflow=settings.DB_POOL_OVERFLOW,
        pool_recycle=3600,
        pool_pre_ping=True
    ) if "mysql" in settings.DATABASE_URL else {}),
    echo=settings.DEBUG,
)

AsyncSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


async def get_db():
    """获取数据库会话"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ==================== Redis 客户端 ====================

_redis_client = None


def _init_redis():
    """延迟初始化 Redis 连接，避免启动时无 Redis 服务导致崩溃"""
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    try:
        import redis.asyncio as aioredis
        _redis_client = aioredis.from_url(
            settings.REDIS_URL,
            decode_responses=False,
            socket_connect_timeout=3,
            socket_timeout=5,
        )
        logger.info("Redis client initialized: %s", settings.REDIS_URL)
    except Exception as e:
        logger.warning("Redis unavailable — Agent sessions will not persist: %s", e)
        _redis_client = None
    return _redis_client


def get_redis():
    """获取 Redis 客户端（可能为 None）"""
    return _init_redis()


# ==================== 核心引擎（单例） ====================

vector_store = VectorStoreManager()
rag_engine = RAGEngine(vector_store)
agent_engine = AgentEngine(rag_engine, vector_store, redis_client=_init_redis())


def get_vector_store() -> VectorStoreManager:
    return vector_store


def get_rag_engine() -> RAGEngine:
    return rag_engine


def get_agent_engine() -> AgentEngine:
    return agent_engine


# ==================== 鉴权 ====================

security = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[dict]:
    """解析当前用户（可选鉴权）"""
    if not credentials:
        return None
    payload = decode_token(credentials.credentials)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期",
        )
    return payload


async def require_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> dict:
    """强制鉴权"""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请先登录",
        )
    payload = decode_token(credentials.credentials)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期",
        )
    # 仅允许 access token 访问业务接口
    if payload.get("type") == "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh Token 不能用于业务接口",
        )
    return payload


async def require_admin(
    user: dict = Depends(require_user),
) -> dict:
    """要求管理员角色"""
    role = user.get("role", "")
    if role != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="权限不足，仅管理员可操作",
        )
    return user


# ==================== 工具函数 ====================

def get_user_id(user: dict | None) -> int | None:
    """从 JWT payload 安全提取 user_id"""
    if not user:
        return None
    sub = user.get("sub")
    return int(sub) if sub is not None else None
