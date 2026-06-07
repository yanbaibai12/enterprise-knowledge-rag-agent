"""
认证服务
"""
from typing import Optional
import bcrypt as _bcrypt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from models.database import User
from models.schemas import RegisterRequest
from utils.jwt_utils import create_access_token, create_refresh_token, decode_token


def _hash_password(password: str) -> str:
    """bcrypt 密码哈希（自动截断 72 字节）"""
    salt = _bcrypt.gensalt(rounds=12)
    return _bcrypt.hashpw(password[:72].encode('utf-8'), salt).decode('utf-8')


def _verify_password(plain: str, hashed: str) -> bool:
    """验证密码（自动截断 72 字节）"""
    try:
        return _bcrypt.checkpw(plain[:72].encode('utf-8'), hashed.encode('utf-8'))
    except Exception:
        return False


def _make_token_pair(user: User) -> dict:
    """生成 access + refresh 双 Token"""
    return {
        "access_token": create_access_token(user.id, user.username, user.role),
        "refresh_token": create_refresh_token(user.id, user.username),
        "token_type": "bearer",
        "expires_in": 900,  # 15分钟
        "user": {
            "id": user.id,
            "username": user.username,
            "real_name": user.real_name,
            "email": user.email,
            "role": user.role,
        },
    }


class AuthService:

    @staticmethod
    async def register(db: AsyncSession, req: RegisterRequest) -> dict:
        """用户注册"""
        result = await db.execute(select(User).where(User.username == req.username))
        if result.scalar_one_or_none():
            return {"success": False, "message": "用户名已存在"}

        user = User(
            username=req.username,
            password_hash=_hash_password(req.password),
            real_name=req.real_name,
            email=req.email,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

        return {
            "success": True,
            "message": "注册成功",
            "data": _make_token_pair(user),
        }

    @staticmethod
    async def login(db: AsyncSession, username: str, password: str) -> dict:
        """用户登录"""
        result = await db.execute(select(User).where(User.username == username))
        user = result.scalar_one_or_none()

        if not user or not _verify_password(password, user.password_hash):
            return {"success": False, "message": "用户名或密码错误"}

        if not user.is_active:
            return {"success": False, "message": "账户已被禁用"}

        return {
            "success": True,
            "message": "登录成功",
            "data": _make_token_pair(user),
        }

    @staticmethod
    async def refresh_access_token(db: AsyncSession, refresh_token: str) -> dict:
        """使用 Refresh Token 换取新的 Access Token"""
        payload = decode_token(refresh_token)
        if not payload:
            return {"success": False, "message": "Refresh Token 无效或已过期"}

        # 必须是 refresh 类型的 token
        if payload.get("type") != "refresh":
            return {"success": False, "message": "Token 类型错误，请使用 Refresh Token"}

        user_id = payload.get("sub")
        if not user_id:
            return {"success": False, "message": "Token 格式错误"}

        # 验证用户是否存在且活跃
        result = await db.execute(select(User).where(User.id == int(user_id)))
        user = result.scalar_one_or_none()
        if not user or not user.is_active:
            return {"success": False, "message": "用户不存在或已禁用"}

        # 生成新的 access token 和 refresh token
        return {
            "success": True,
            "message": "Token 刷新成功",
            "data": {
                "access_token": create_access_token(user.id, user.username, user.role),
                "refresh_token": create_refresh_token(user.id, user.username),
                "token_type": "bearer",
                "expires_in": 900,
            },
        }

    @staticmethod
    def verify_token(token: str) -> Optional[dict]:
        """验证 Token"""
        return decode_token(token)
