"""
统一日志配置
"""
import logging
import sys
from config.settings import settings


def setup_logging() -> None:
    """配置结构化日志，输出到 stdout"""
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    from core.trace import get_trace_id

    class TraceIdFormatter(logging.Formatter):
        def format(self, record):
            record.trace_id = get_trace_id() or "-"
            return super().format(record)

    handler.setFormatter(
        TraceIdFormatter(
            fmt="%(asctime)s | %(levelname)-8s | %(trace_id)s | %(name)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]

    # 降低第三方库日志噪音
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)
    logging.getLogger("aiomysql").setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging initialized | level=%s | app=%s v%s",
        settings.LOG_LEVEL, settings.APP_NAME, settings.APP_VERSION,
    )
