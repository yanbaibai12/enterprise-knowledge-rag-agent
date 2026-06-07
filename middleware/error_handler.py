"""
全局异常处理中间件
"""
import traceback
from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from models.schemas import Result
import logging

logger = logging.getLogger(__name__)


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """全局异常捕获中间件"""

    async def dispatch(self, request: Request, call_next):
        try:
            response = await call_next(request)
            return response
        except Exception as exc:
            logger.error(f"Unhandled exception: {traceback.format_exc()}")
            return JSONResponse(
                status_code=500,
                content=Result.error(
                    message=f"服务器内部错误: {str(exc)}" if str(exc) else "服务器内部错误",
                ),
            )


async def business_exception_handler(request: Request, exc: HTTPException):
    """业务异常（HTTPException）"""
    return JSONResponse(
        status_code=exc.status_code,
        content=Result.error(message=exc.detail, code=exc.status_code),
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """请求参数校验异常"""
    errors = []
    for error in exc.errors():
        errors.append({
            "field": ".".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
        })
    return JSONResponse(
        status_code=422,
        content=Result.error(message=f"参数校验失败: {errors}", code=422),
    )
