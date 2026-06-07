"""
核心链路集成测试：健康检查
验证 /health 端点能正确返回数据库、Redis、Qdrant 的连通状态
"""
import pytest
from httpx import AsyncClient


class TestHealth:
    """健康检查端点"""

    async def test_health_returns_200_or_503(self, client: AsyncClient):
        """健康检查能正常响应（DB 通常 OK，Redis/Qdrant 取决于环境）"""
        resp = await client.get("/health")
        assert resp.status_code in (200, 503)

        body = resp.json()
        assert "status" in body
        assert "version" in body
        assert "checks" in body
        assert "database" in body["checks"]
        assert "redis" in body["checks"]
        assert "qdrant" in body["checks"]

    async def test_health_database_ok(self, client: AsyncClient):
        """健康检查 — 数据库连通性正常（SQLite 测试库）"""
        resp = await client.get("/health")
        body = resp.json()
        # SQLite 测试数据库应当可用
        assert body["checks"]["database"] == "ok"

    async def test_health_response_format(self, client: AsyncClient):
        """健康检查 — 返回格式完整"""
        resp = await client.get("/health")
        body = resp.json()

        # 每个组件检查值都是字符串
        for key in ("database", "redis", "qdrant"):
            assert isinstance(body["checks"][key], str)

        # version 非空
        assert len(body["version"]) > 0
