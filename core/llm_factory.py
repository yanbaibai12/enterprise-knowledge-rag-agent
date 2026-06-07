"""
LLM 工厂 — 统一创建各种 LLM 实例
支持 OpenAI / Ollama / DeepSeek 等
"""
import logging
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from config.settings import settings

logger = logging.getLogger(__name__)


class OllamaEmbeddings(Embeddings):
    """使用 Ollama 原生 /api/embeddings 接口的 Embedding 类"""

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self._api_url = base_url.rstrip("/").replace("/v1", "") + "/api/embeddings"
        self._batch_size = settings.EMBEDDING_BATCH_SIZE

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._call(prompt=t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._call(prompt=text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量并行嵌入，大幅提升向量化速度"""
        if not texts:
            return []
        results: List[List[float]] = [None] * len(texts)  # type: ignore
        with ThreadPoolExecutor(max_workers=self._batch_size) as executor:
            future_to_idx = {
                executor.submit(self._call, text): i
                for i, text in enumerate(texts)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        return results

    def _call(self, prompt: str) -> List[float]:
        resp = requests.post(
            self._api_url,
            json={"model": self.model, "prompt": prompt},
            timeout=settings.LLM_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]


def create_chat_model(
    temperature: float = None,
    max_tokens: int = None,
    streaming: bool = False
) -> BaseChatModel:
    """创建 LLM 对话模型，根据 provider 决定是否传递 stream_options"""
    model_kwargs = {}
    
    # 根据 provider 决定是否添加 stream_options
    if streaming and settings.LLM_PROVIDER in ("openai", "deepseek"):
        # OpenAI 和 DeepSeek 支持 stream_options
        model_kwargs["stream_options"] = {"include_usage": True}
    
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        temperature=temperature if temperature is not None else settings.LLM_TEMPERATURE,
        max_tokens=max_tokens if max_tokens is not None else settings.LLM_MAX_TOKENS,
        streaming=streaming,
        timeout=settings.LLM_REQUEST_TIMEOUT,
        model_kwargs=model_kwargs if model_kwargs else {},
    )


def create_embeddings() -> OllamaEmbeddings:
    """创建 Embedding 模型（使用 Ollama 原生 API）"""
    return OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.EMBEDDING_BASE_URL,  # 使用独立的 Embedding 地址
    )




# 模型定价表 ($/1M tokens)，Ollama 本地模型成本为 0
_MODEL_PRICING = {
    "gpt-4o":              {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":         {"input": 0.15,  "output": 0.60},
    "gpt-4-turbo":         {"input": 10.00, "output": 30.00},
    "gpt-3.5-turbo":       {"input": 0.50,  "output": 1.50},
    "deepseek-chat":       {"input": 0.14,  "output": 0.28},
    "deepseek-reasoner":   {"input": 0.55,  "output": 2.19},
}


def extract_token_usage(msg) -> dict:
    """从 AIMessage 响应中提取 token 用量信息。

    兼容不同 LangChain 版本和不同 LLM 后端的返回格式。
    返回 {"input_tokens": int, "output_tokens": int, "total_tokens": int}
    """
    if msg is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    # ── 路径 1：usage_metadata（langchain-core >= 0.3）──
    um = getattr(msg, 'usage_metadata', None) or {}
    if um:
        inp = um.get("input_tokens", 0) or um.get("prompt_tokens", 0)
        out = um.get("output_tokens", 0) or um.get("completion_tokens", 0)
        total = um.get("total_tokens", 0) or (inp + out)
        if total > 0:
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}

    # ── 路径 2：response_metadata["token_usage"]（OpenAI / Ollama 标准格式）──
    rm = getattr(msg, 'response_metadata', None) or {}
    tu = rm.get("token_usage", None)
    if isinstance(tu, dict):
        inp = tu.get("prompt_tokens", 0) or tu.get("input_tokens", 0)
        out = tu.get("completion_tokens", 0) or tu.get("output_tokens", 0)
        total = tu.get("total_tokens", 0) or (inp + out)
        if total > 0:
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}

    # ── 路径 3：response_metadata 扁平字段 ──
    if rm:
        flat_keys = ("total_tokens", "prompt_tokens", "completion_tokens",
                     "input_tokens", "output_tokens", "token_count")
        if any(k in rm for k in flat_keys):
            inp = rm.get("prompt_tokens", rm.get("input_tokens", 0))
            out = rm.get("completion_tokens", rm.get("output_tokens", 0))
            total = rm.get("total_tokens", rm.get("token_count", 0)) or (inp + out)
            if total > 0:
                return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}

    # ── 路径 4：检查 msg 自身的 additional_kwargs ──
    ak = getattr(msg, 'additional_kwargs', None) or {}
    if ak:
        tu2 = ak.get("token_usage", None)
        if isinstance(tu2, dict):
            inp = tu2.get("prompt_tokens", 0) or tu2.get("input_tokens", 0)
            out = tu2.get("completion_tokens", 0) or tu2.get("output_tokens", 0)
            total = tu2.get("total_tokens", 0) or (inp + out)
            if total > 0:
                return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}

    # ── 路径 5：llm_output（部分 LangChain 版本存放位置）──
    lo = getattr(msg, 'llm_output', None) or {}
    if isinstance(lo, dict):
        tu3 = lo.get("token_usage", None)
        if isinstance(tu3, dict):
            inp = tu3.get("prompt_tokens", 0) or tu3.get("input_tokens", 0)
            out = tu3.get("completion_tokens", 0) or tu3.get("output_tokens", 0)
            total = tu3.get("total_tokens", 0) or (inp + out)
            if total > 0:
                return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}

    # ── 路径 6：兜底 — 基于字符数估算 ──
    content = getattr(msg, 'content', '') or ''
    if isinstance(content, str) and content.strip():
        # 中英文混合场景：~2.5 字符/token（输入），输出即 content 本身
        estimated_output = max(1, len(content) // 2)
        logger.debug(
            "Token usage not found in metadata, using char-based estimate: "
            "output≈%d | response_metadata keys=%s | usage_metadata=%s",
            estimated_output,
            list(rm.keys()) if rm else 'N/A',
            str(um)[:200] if um else 'N/A',
        )
        return {"input_tokens": 0, "output_tokens": estimated_output, "total_tokens": estimated_output}

    # 真正拿不到任何信息
    logger.debug(
        "extract_token_usage returned 0 — response_metadata keys=%s, usage_metadata=%s",
        list(rm.keys()) if rm else 'N/A',
        str(um)[:200] if um else 'N/A',
    )
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def calculate_cost(input_tokens: int, output_tokens: int, model: str = None) -> float:
    """根据模型定价计算美元成本。未收录的模型（如本地 Ollama）成本为 0。"""
    model = model or settings.LLM_MODEL
    for key, prices in _MODEL_PRICING.items():
        if key in model:
            input_cost = (input_tokens / 1_000_000) * prices["input"]
            output_cost = (output_tokens / 1_000_000) * prices["output"]
            return round(input_cost + output_cost, 8)
    return 0.0


def get_llm_model_name() -> str:
    return settings.LLM_MODEL
