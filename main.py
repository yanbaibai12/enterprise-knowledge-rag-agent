"""
FastAPI 主入口
企业知识库 RAG-Agent 系统
"""
import sys
import os
import asyncio
import time
import uuid
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import HTTPException, RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from config.settings import settings
from core.logging_config import setup_logging
from core.trace import generate_trace_id, set_trace_id
from api.auth import router as auth_router
from api.document import router as document_router
from api.chat import router as chat_router
from api.deps import require_user, require_admin
from middleware.error_handler import (
    ErrorHandlerMiddleware,
    business_exception_handler,
    validation_exception_handler,
)
from middleware.audit import AuditMiddleware
from models.database import Base
from models.schemas import Result
from api.deps import engine

setup_logging()
logger = logging.getLogger(__name__)


# ==================== 生命周期 ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动/关闭时的操作"""

    # ── 数据库迁移 ──
    try:
        from alembic.config import Config as AlembicConfig
        from alembic import command

        _alembic_ini = os.path.join(os.path.dirname(__file__), "alembic.ini")
        _alembic_cfg = AlembicConfig(_alembic_ini)
        await asyncio.to_thread(command.upgrade, _alembic_cfg, "head")
        logger.info("Database migrations completed successfully")
    except Exception as e:
        logger.warning(
            "Alembic migration failed (%s), falling back to create_all", e
        )
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    # ── 恢复卡住的文档处理任务 ──
    from core.background import create_background_task, recover_stuck_documents
    create_background_task(recover_stuck_documents(), name="recover_stuck_docs")

    logger.info(
        "Application starting | name=%s v%s | host=%s:%d | llm=%s",
        settings.APP_NAME, settings.APP_VERSION,
        settings.HOST, settings.PORT, settings.LLM_MODEL,
    )

    yield

    await engine.dispose()
    logger.info("Application shutdown complete")


# ==================== 应用实例 ====================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="基于 FastAPI + LangChain 的企业知识库 RAG-Agent 系统",
    lifespan=lifespan,
)


# ==================== 请求耗时日志中间件 ====================

@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    # trace_id：优先取请求头，否则生成
    trace_id = request.headers.get("X-Trace-Id") or generate_trace_id()
    set_trace_id(trace_id)

    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000

    response.headers["X-Trace-Id"] = trace_id

    logger.info(
        "%s %s | %d | %.1fms",
        request.method, request.url.path,
        response.status_code, duration_ms,
    )

    # Prometheus 指标
    try:
        from core.metrics import http_requests_total, http_request_duration_seconds
        path = request.url.path
        http_requests_total.labels(
            method=request.method, path=path, status_code=str(response.status_code)
        ).inc()
        http_request_duration_seconds.labels(
            method=request.method, path=path
        ).observe(duration_ms / 1000)
    except Exception:
        pass

    return response


# ==================== CORS ====================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


# ==================== 速率限制（Redis 滑动窗口） ====================

# Redis 不可用时的内存 fallback（仅单进程有效）
from collections import defaultdict
_rate_limit_fallback: dict[str, list] = defaultdict(list)

if settings.RATE_LIMIT_ENABLED:
    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        client_ip = request.client.host if request.client else "unknown"
        path = request.url.path

        max_requests = settings.RATE_LIMIT_REQUESTS
        if path.startswith("/auth"):
            max_requests = settings.RATE_LIMIT_AUTH_REQUESTS

        # 尝试使用 Redis（延迟导入，避免循环依赖）
        redis_client = None
        try:
            from api.deps import get_redis
            redis_client = get_redis()
        except Exception:
            pass

        now_ts = time.time()
        window_start = now_ts - 60

        if redis_client:
            key = f"ratelimit:{client_ip}"
            try:
                async with redis_client.pipeline(transaction=True) as pipe:
                    pipe.zremrangebyscore(key, 0, window_start)
                    pipe.zcard(key)
                    results = await pipe.execute()
                current_count = results[1]

                if current_count >= max_requests:
                    logger.warning("Rate limit exceeded | ip=%s | path=%s | count=%d",
                                   client_ip, path, current_count)
                    return JSONResponse(
                        status_code=429,
                        content=Result.error(message="请求过于频繁，请稍后再试", code=429),
                    )

                await redis_client.zadd(key, {f"{now_ts}:{uuid.uuid4().hex[:8]}": now_ts})
                await redis_client.expire(key, 65)
            except Exception:
                pass
        else:
            _rate_limit_fallback[client_ip] = [
                t for t in _rate_limit_fallback[client_ip] if t > window_start
            ]
            if len(_rate_limit_fallback[client_ip]) >= max_requests:
                logger.warning("Rate limit exceeded (memory) | ip=%s | path=%s", client_ip, path)
                return JSONResponse(
                    status_code=429,
                    content=Result.error(message="请求过于频繁，请稍后再试", code=429),
                )
            _rate_limit_fallback[client_ip].append(now_ts)

        return await call_next(request)


# 全局异常处理 + 审计日志
app.add_middleware(AuditMiddleware)
app.add_middleware(ErrorHandlerMiddleware)
app.add_exception_handler(HTTPException, business_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)

# ==================== 路由 ====================

app.include_router(auth_router)
app.include_router(document_router)
app.include_router(chat_router)


# ==================== 健康检查 ====================

# ==================== 静态文件 & 前端页面 ====================

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    @app.get("/", tags=["前端"])
    async def index():
        """返回前端页面"""
        return FileResponse(os.path.join(_STATIC_DIR, "index.html"))


@app.get("/health", tags=["系统"])
async def health():
    """健康检查：验证数据库、Redis、Qdrant 连通性"""
    checks: dict[str, str] = {}

    # 数据库
    try:
        from sqlalchemy import text
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {e}"

    # Redis
    try:
        from api.deps import get_redis
        r = get_redis()
        if r is None:
            checks["redis"] = "unavailable"
        else:
            await r.ping()
            checks["redis"] = "ok"
    except Exception as e:
        checks["redis"] = f"error: {e}"

    # Qdrant — 复用 vector_store 已有连接，避免本地模式锁冲突
    try:
        from api.deps import get_vector_store
        vs = get_vector_store()
        vs.get_collection_stats()
        checks["qdrant"] = "ok"
    except Exception as e:
        checks["qdrant"] = f"error: {e}"

    all_ok = all(v == "ok" for v in checks.values())
    status_code = 200 if all_ok else 503

    return JSONResponse(
        content={
            "status": "healthy" if all_ok else "degraded",
            "version": settings.APP_VERSION,
            "checks": checks,
        },
        status_code=status_code,
    )


@app.get("/metrics", tags=["系统"])
async def metrics():
    """Prometheus 监控指标端点"""
    from core.metrics import metrics_bytes
    from fastapi.responses import Response
    return Response(content=metrics_bytes(), media_type="text/plain; charset=utf-8")


# ==================== 配置热更新 ====================

@app.post("/admin/reload-config", tags=["系统管理"])
async def reload_config(
    user: dict = Depends(require_admin),
):
    """重新加载 .env 配置文件（无需重启服务，仅管理员）"""
    try:
        from pydantic_settings import BaseSettings
        # 重新读取 .env 并更新 settings 实例
        new_settings = settings.__class__()  # type: ignore
        for field_name in new_settings.model_fields:
            new_val = getattr(new_settings, field_name)
            setattr(settings, field_name, new_val)
        logger.info("Configuration reloaded successfully")
        return Result.success(message="配置已重新加载")
    except Exception as e:
        logger.error("Config reload failed: %s", e)
        return Result.error(message=f"配置重新加载失败: {e}", code=500)


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
