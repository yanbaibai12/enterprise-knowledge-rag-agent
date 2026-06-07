"""
核心链路集成测试：认证
覆盖注册 → 登录 → Token 校验完整链路
"""
import pytest
from httpx import AsyncClient
from tests.conftest import register_user, login_and_get_token, auth_headers


class TestRegister:
    """用户注册"""

    async def test_register_success(self, client: AsyncClient):
        """注册新用户 — 返回 Token"""
        resp = await client.post("/auth/register", json={
            "username": "newuser",
            "password": "pass123456",
            "email": "new@test.com",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert "access_token" in body["data"]
        assert body["data"]["user"]["username"] == "newuser"

    async def test_register_duplicate_username(self, client: AsyncClient):
        """重复用户名注册 — 返回 400"""
        await register_user(client, "dupuser", "pass123456")
        resp = await client.post("/auth/register", json={
            "username": "dupuser",
            "password": "pass123456",
        })
        assert resp.status_code == 400

    async def test_register_missing_password(self, client: AsyncClient):
        """缺少密码 — 返回 422"""
        resp = await client.post("/auth/register", json={
            "username": "nopass",
        })
        assert resp.status_code == 422

    async def test_register_short_password(self, client: AsyncClient):
        """密码过短 — 返回 422"""
        resp = await client.post("/auth/register", json={
            "username": "shortpass",
            "password": "12",
        })
        assert resp.status_code == 422


class TestLogin:
    """用户登录"""

    async def test_login_success(self, client: AsyncClient):
        """正确凭据登录 — 返回 Token"""
        await register_user(client, "loginuser", "pass123456")
        resp = await client.post("/auth/login", json={
            "username": "loginuser",
            "password": "pass123456",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert "access_token" in body["data"]
        assert body["data"]["token_type"] == "bearer"

    async def test_login_wrong_password(self, client: AsyncClient):
        """错误密码 — 返回 401"""
        await register_user(client, "wrongpw", "pass123456")
        resp = await client.post("/auth/login", json={
            "username": "wrongpw",
            "password": "wrongpassword",
        })
        assert resp.status_code == 401

    async def test_login_nonexistent_user(self, client: AsyncClient):
        """用户不存在 — 返回 401"""
        resp = await client.post("/auth/login", json={
            "username": "nouser",
            "password": "pass123456",
        })
        assert resp.status_code == 401


class TestMe:
    """获取当前用户信息"""

    async def test_me_with_valid_token(self, client: AsyncClient):
        """有效 Token — 返回用户信息"""
        await register_user(client, "meuser", "pass123456")
        token = await login_and_get_token(client, "meuser", "pass123456")
        resp = await client.get("/auth/me", headers=auth_headers(token))
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["username"] == "meuser"

    async def test_me_without_token(self, client: AsyncClient):
        """无 Token — 返回 401"""
        resp = await client.get("/auth/me")
        assert resp.status_code == 401

    async def test_me_with_invalid_token(self, client: AsyncClient):
        """伪造 Token — 返回 401"""
        resp = await client.get("/auth/me", headers=auth_headers("invalid-token"))
        assert resp.status_code == 401
