"""
审计日志中间件 — 记录关键操作
"""
import time
import logging
import json
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger("audit")

# 需要审计的关键操作路径
AUDIT_PATHS = {
    "/auth/login": "用户登录",
    "/auth/register": "用户注册",
    "/auth/refresh": "Token 刷新",
    "/documents/upload": "上传文档",
    "/documents/upload/batch": "批量上传文档",
    "/documents/": "文档操作",  # GET/DELETE 匹配
    "/chat/rag": "RAG 问答",
    "/chat/agent": "Agent 对话",
    "/admin/reload-config": "配置热更新",
}


class AuditMiddleware(BaseHTTPMiddleware):
    """审计日志中间件 — 记录用户操作、IP、耗时"""

    async def dispatch(self, request: Request, call_next: callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000

        # 只审计关键路径的非 GET 请求
        path = request.url.path
        if request.method == "GET" and not path.startswith("/documents/"):
            return response

        # 匹配审计路径
        audit_action = None
        for prefix, action in AUDIT_PATHS.items():
            if path.startswith(prefix):
                audit_action = action
                break

        if not audit_action:
            return response

        # 提取用户信息
        username = "anonymous"
        user_id = ""
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            try:
                from utils.jwt_utils import decode_token
                payload = decode_token(auth_header[7:])
                if payload:
                    username = payload.get("username", "unknown")
                    user_id = payload.get("sub", "")
            except Exception:
                pass

        log_entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "user_id": str(user_id),
            "username": username,
            "action": audit_action,
            "method": request.method,
            "path": path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 1),
            "client_ip": request.client.host if request.client else "unknown",
            "user_agent": request.headers.get("User-Agent", "")[:200],
        }

        logger.info("AUDIT | %s", json.dumps(log_entry, ensure_ascii=False))
        return response
