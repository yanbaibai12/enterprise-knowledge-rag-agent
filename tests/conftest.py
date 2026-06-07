"""
测试配置文件 — SQLite 数据库 + httpx AsyncClient
"""
import os
import sys

# ==================== 环境变量（必须在导入 app 前设置） ====================
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TEST_DB_PATH = os.path.join(_PROJECT_ROOT, "test.db")
os.environ["SQLITE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH}"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["REDIS_HOST"] = ""
os.environ["QDRANT_HOST"] = "localhost"

sys.path.insert(0, _PROJECT_ROOT)

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from main import app
from models.database import Base
from api.deps import engine


# ==================== 表结构初始化 ====================

@pytest_asyncio.fixture(loop_scope="session", autouse=True)
async def ensure_tables():
    """Session 级：在所有测试前确保表结构已创建"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# ==================== Fixtures ====================

@pytest_asyncio.fixture
async def client():
    """函数级 httpx 客户端"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest_asyncio.fixture(autouse=True)
async def clean_db():
    """每个测试后清理表数据（保留表结构）"""
    yield
    try:
        async with engine.begin() as conn:
            for table in reversed(Base.metadata.sorted_tables):
                await conn.execute(table.delete())
            await conn.commit()
    except Exception:
        pass


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_db():
    """测试会话结束后删除 SQLite 文件（Windows 文件锁重试）"""
    yield
    import time
    for attempt in range(5):
        try:
            if os.path.exists(_TEST_DB_PATH):
                os.remove(_TEST_DB_PATH)
            break
        except PermissionError:
            if attempt < 4:
                time.sleep(0.5)


# ==================== 辅助函数 ====================

async def register_user(client: AsyncClient, username: str = "testuser", password: str = "test123456") -> dict:
    resp = await client.post("/auth/register", json={
        "username": username,
        "password": password,
    })
    return resp.json()


async def login_and_get_token(client: AsyncClient, username: str = "testuser", password: str = "test123456") -> str:
    resp = await client.post("/auth/login", json={
        "username": username,
        "password": password,
    })
    data = resp.json()
    return data["data"]["access_token"]


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}
