"""
可观测性指标 — Prometheus 格式

指标清单：
  - http_requests_total        按 method/path/status 的请求计数
  - http_request_duration_seconds  请求耗时直方图
  - llm_tokens_total           按 model/type 的 Token 用量
  - llm_request_duration_seconds   LLM 调用耗时
  - ttft_seconds              首 Token 延迟直方图
"""
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST


# ==================== HTTP 指标 ====================

http_requests_total = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status_code"],
)

http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

# ==================== LLM 指标 ====================

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total LLM tokens consumed",
    ["model", "type"],  # type = input / output
)

llm_request_duration_seconds = Histogram(
    "llm_request_duration_seconds",
    "LLM request duration in seconds",
    ["model"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
)

# ==================== 首 Token 延迟 (TTFT) ====================

ttft_seconds = Histogram(
    "ttft_seconds",
    "Time to first token (TTFT) in seconds",
    ["mode"],  # mode = rag / agent
    buckets=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0),
)

# ==================== 业务指标 ====================

active_sessions = Gauge(
    "rag_active_sessions",
    "Active conversation sessions",
)

documents_total = Gauge(
    "rag_documents_total",
    "Total documents in knowledge base",
)


def metrics_bytes() -> bytes:
    """生成 Prometheus 文本格式的指标输出"""
    return generate_latest()
