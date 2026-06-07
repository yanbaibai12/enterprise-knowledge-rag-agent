"""
分布式追踪 — trace_id 上下文管理

通过 contextvars 在整个请求链路中传递 trace_id，
同时注入到日志记录和响应头中。
"""
import uuid
import logging
import contextvars

_trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "trace_id", default=""
)


def generate_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def get_trace_id() -> str:
    return _trace_id_var.get()


def set_trace_id(trace_id: str) -> None:
    _trace_id_var.set(trace_id)


class TraceIdFilter(logging.Filter):
    """logging Filter — 将 trace_id 注入 LogRecord"""
    def filter(self, record):
        record.trace_id = get_trace_id() or "-"
        return True
