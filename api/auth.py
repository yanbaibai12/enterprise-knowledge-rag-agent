"""
认证接口
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from models.schemas import LoginRequest, RegisterRequest, RefreshRequest, Result
from services.auth_service import AuthService
from api.deps import get_db, require_user

router = APIRouter(prefix="/auth", tags=["认证"])


@router.post("/register")
async def register(req: RegisterRequest, db: AsyncSession = Depends(get_db)):
    """用户注册"""
    result = await AuthService.register(db, req)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return Result.success(result["data"], result["message"])


@router.post("/login")
async def login(req: LoginRequest, db: AsyncSession = Depends(get_db)):
    """用户登录"""
    result = await AuthService.login(db, req.username, req.password)
    if not result["success"]:
        raise HTTPException(status_code=401, detail=result["message"])
    return Result.success(result["data"], result["message"])


@router.post("/refresh")
async def refresh(req: RefreshRequest, db: AsyncSession = Depends(get_db)):
    """刷新 Token — 用 Refresh Token 换取新的 Access Token"""
    result = await AuthService.refresh_access_token(db, req.refresh_token)
    if not result["success"]:
        raise HTTPException(status_code=401, detail=result["message"])
    return Result.success(result["data"], result["message"])


@router.get("/me")
async def me(user: dict = Depends(require_user)):
    """获取当前用户信息"""
    return Result.success({
        "user_id": user.get("sub"),
        "username": user.get("username"),
        "role": user.get("role", "USER"),
    })
