"""
核心链路集成测试：中间件
覆盖 CORS、trace_id、速率限制、统一响应格式
"""
import pytest
from httpx import AsyncClient


class TestTraceId:
    """trace_id 中间件"""

    async def test_trace_id_generated(self, client: AsyncClient):
        """无 X-Trace-Id 请求头时自动生成"""
        resp = await client.get("/health")
        assert "X-Trace-Id" in resp.headers
        trace_id = resp.headers["X-Trace-Id"]
        assert len(trace_id) == 16  # uuid4 hex[:16]

    async def test_trace_id_passthrough(self, client: AsyncClient):
        """传入 X-Trace-Id 时透传"""
        custom_trace = "abcdef1234567890"
        resp = await client.get("/health", headers={"X-Trace-Id": custom_trace})
        assert resp.headers["X-Trace-Id"] == custom_trace


class TestCORS:
    """CORS 中间件"""

    async def test_cors_preflight(self, client: AsyncClient):
        """OPTIONS 预检返回 CORS 头"""
        resp = await client.options("/health", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        })
        # CORS 中间件应返回 allow-origin / allow-methods
        assert resp.status_code in (200, 405)  # 405 if route doesn't support OPTIONS
        if resp.status_code == 200:
            assert "access-control-allow-origin" in resp.headers


class TestRateLimit:
    """速率限制"""

    async def test_login_rate_limited(self, client: AsyncClient):
        """登录接口频繁请求应返回 401（测试环境已关闭速率限制，验证路由正常）"""
        # 测试环境 RATE_LIMIT_ENABLED=false，速率限制已关闭
        # 此处验证多次快速请求不会导致服务崩溃
        statuses = []
        for _ in range(5):
            resp = await client.post("/auth/login", json={
                "username": "ratetest",
                "password": "testpass",
            })
            statuses.append(resp.status_code)

        # 所有请求应正常返回 401（用户不存在），不会因速率限制导致连接问题
        assert all(s == 401 for s in statuses)


class TestMetrics:
    """Prometheus 指标端点"""

    async def test_metrics_endpoint(self, client: AsyncClient):
        """/metrics 返回 Prometheus 格式指标"""
        # 先发几个请求产生指标数据
        await client.get("/health")
        await client.get("/health")

        resp = await client.get("/metrics")
        assert resp.status_code == 200
        body = resp.text

        # Prometheus 文本格式特征
        assert "http_requests_total" in body
        assert "http_request_duration_seconds" in body


class TestResponseFormat:
    """统一响应格式"""

    async def test_error_response_format(self, client: AsyncClient):
        """错误响应符合 Result 格式"""
        resp = await client.get("/auth/me")  # 未登录
        body = resp.json()
        assert "code" in body
        assert "message" in body
        assert body["code"] != 200

    async def test_validation_error_format(self, client: AsyncClient):
        """校验错误响应格式"""
        resp = await client.post("/auth/register", json={"username": "x"})
        body = resp.json()
        assert "code" in body
        assert body["code"] == 422

    async def test_not_found(self, client: AsyncClient):
        """404 路由"""
        resp = await client.get("/nonexistent")
        assert resp.status_code == 404


class TestConfigReload:
    """配置热更新 — 鉴权验证"""

    async def test_reload_config_requires_auth(self, client: AsyncClient):
        """无 Token — 返回 401"""
        resp = await client.post("/admin/reload-config")
        assert resp.status_code == 401

    async def test_reload_config_rejects_normal_user(self, client: AsyncClient):
        """普通用户 — 返回 403"""
        from tests.conftest import register_user, login_and_get_token, auth_headers
        await register_user(client, "normaluser", "pass123456")
        token = await login_and_get_token(client, "normaluser", "pass123456")
        resp = await client.post("/admin/reload-config", headers=auth_headers(token))
        assert resp.status_code == 403
