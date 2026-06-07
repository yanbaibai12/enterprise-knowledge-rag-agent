"""
RAG 引擎 — 检索增强生成核心
处理 Query 改写 → 检索 → 上下文压缩 → 生成的完整链路
"""
import logging
import contextvars
import re
from typing import List, Tuple, AsyncIterator
from langchain_core.documents import Document as LangChainDoc
from langchain_core.prompts import ChatPromptTemplate
from config.settings import settings
from core.llm_factory import create_chat_model, extract_token_usage, calculate_cost, get_llm_model_name
from core.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


# ==================== RAG Prompt 模板 ====================

RAG_SYSTEM_PROMPT = """你是一个企业知识库智能助手。请严格基于以下提供的文档内容回答问题。

规则：
1. 只能使用下面【参考文档】中的内容回答，不要引入外部知识
2. 如果文档内容不足以回答，请明确说"根据已有资料，暂时无法回答这个问题"
3. 回答要简洁清晰，列出要点时可使用序号
4. 每个回答末尾都附上【来源】注明使用了哪些文档"""

RAG_USER_PROMPT = """【参考文档】
{context}

【用户问题】
{question}

请回答："""


# ==================== RAG Engine ====================

class RAGEngine:
    """RAG 检索增强生成引擎"""

    # 通用查询模式 - 这些查询不需要检索文档
    GENERIC_QUERY_PATTERNS = [
        r'^(你好|您好|嗨|哈喽|hey|hi|hello)$',
        r'^(谢谢|感谢|多谢|thanks|thank you)$',
        r'^(再见|拜拜|bye|goodbye)$',
        r'^(你是谁|你是什么|what are you|who are you)$',
        r'^(在吗|在不在|在不在啊)$',
        r'^(测试|test|testing)$',
        r'^(ok|好的|嗯|哦|啊|呀|呢|吧)$',
        r'^(哈哈|嘻嘻|呵呵|嘿嘿)$',
        r'^(什么|怎么|如何|为什么|哪里|谁|几|多少)$',  # 单独疑问词
        r'^(请问|请|麻烦|帮忙)$',  # 单独礼貌用语
    ]
    
    # 通用查询响应模板
    GENERIC_RESPONSES = {
        'greeting': '你好！我是企业知识库智能助手，可以帮你查询和分析企业文档。请问有什么可以帮你的？',
        'thanks': '不客气！如果还有其他问题，随时可以问我。',
        'farewell': '再见！有需要随时回来找我。',
        'identity': '我是企业知识库智能助手，基于 RAG 技术，可以帮你从企业文档中查找信息、回答问题。',
        'testing': '系统运行正常！有什么可以帮你的吗？',
        'default': '你好！我是企业知识库智能助手。请问你想了解什么？可以问我关于企业文档的问题。',
    }

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("user", RAG_USER_PROMPT),
        ])
        self._last_tokens_ctx: contextvars.ContextVar = contextvars.ContextVar(
            'last_tokens',
            default={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )

    @property
    def last_tokens(self) -> dict:
        """流式调用结束后可读取本次 LLM 调用的 token 用量（请求隔离）"""
        return self._last_tokens_ctx.get()

    def query(self, question: str, top_k: int = None) -> Tuple[str, List[dict], dict]:
        """
        同步 RAG 问答
        返回: (回答文本, 来源列表, token_info_dict)
        """
        # 检查是否为通用查询
        is_generic, response_type = self._is_generic_query(question)
        if is_generic:
            response_text = self.GENERIC_RESPONSES.get(response_type, self.GENERIC_RESPONSES['default'])
            return response_text, [], {
                "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost": 0.0
            }
        
        docs = self.vector_store.hybrid_search(question, top_k)

        if not docs:
            return "根据已有资料，暂时无法回答这个问题。", [], {
                "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost": 0.0
            }

        context = self._build_context(docs)
        sources = self._extract_sources(docs)

        llm = create_chat_model()
        messages = self.prompt.format_messages(context=context, question=question)
        response = llm.invoke(messages)

        token_info = extract_token_usage(response)
        token_info["cost"] = calculate_cost(
            token_info["input_tokens"], token_info["output_tokens"]
        )
        token_info["model"] = get_llm_model_name()
        logger.debug("RAG query tokens: %s", token_info)
        self._last_tokens_ctx.set(token_info)

        return response.content, sources, token_info

    async def query_stream(
        self, question: str, top_k: int = None
    ) -> AsyncIterator[Tuple[str, List[dict]]]:
        """
        流式 RAG 问答
        每次 yield: (增量文本, 来源列表)
        第一条包含 sources，后续 sources 为空
        流结束后可通过 last_tokens 属性获取 token 用量
        """
        # 检查是否为通用查询
        is_generic, response_type = self._is_generic_query(question)
        if is_generic:
            response_text = self.GENERIC_RESPONSES.get(response_type, self.GENERIC_RESPONSES['default'])
            self._last_tokens_ctx.set({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
            yield response_text, []
            return
        
        docs = self.vector_store.hybrid_search(question, top_k)

        if not docs:
            self._last_tokens_ctx.set({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
            yield "根据已有资料，暂时无法回答这个问题。", []
            return

        context = self._build_context(docs)
        sources = self._extract_sources(docs)

        llm = create_chat_model(streaming=True)
        messages = self.prompt.format_messages(context=context, question=question)

        self._last_tokens_ctx.set({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        first = True

        async for event in llm.astream_events(messages, version="v2"):
            kind = event.get("event", "")

            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    if first:
                        yield chunk.content, sources
                        first = False
                    else:
                        yield chunk.content, []

            elif kind == "on_chat_model_end":
                output = event.get("data", {}).get("output")
                if output:
                    token_info = extract_token_usage(output)
                    token_info["cost"] = calculate_cost(
                        token_info["input_tokens"], token_info["output_tokens"]
                    )
                    token_info["model"] = get_llm_model_name()
                    self._last_tokens_ctx.set(token_info)
                    logger.debug("RAG stream tokens: %s", token_info)

    def simple_search(self, query: str, top_k: int = None) -> List[dict]:
        """纯检索（不生成），用于预览"""
        # 检查是否为通用查询
        is_generic, _ = self._is_generic_query(query)
        if is_generic:
            return []
        
        docs = self.vector_store.hybrid_search(query, top_k)
        return self._extract_sources(docs)

    # ==================== 私有方法 ====================

    def _is_generic_query(self, question: str) -> Tuple[bool, str]:
        """
        检测是否为通用查询（问候、感谢等）
        返回: (是否为通用查询, 响应类型)
        """
        question_lower = question.strip().lower()
        
        # 检查是否匹配通用查询模式
        for pattern in self.GENERIC_QUERY_PATTERNS:
            if re.match(pattern, question_lower, re.IGNORECASE):
                # 根据模式确定响应类型
                if re.match(r'^(你好|您好|嗨|哈喽|hey|hi|hello)$', question_lower, re.IGNORECASE):
                    return True, 'greeting'
                elif re.match(r'^(谢谢|感谢|多谢|thanks|thank you)$', question_lower, re.IGNORECASE):
                    return True, 'thanks'
                elif re.match(r'^(再见|拜拜|bye|goodbye)$', question_lower, re.IGNORECASE):
                    return True, 'farewell'
                elif re.match(r'^(你是谁|你是什么|what are you|who are you)$', question_lower, re.IGNORECASE):
                    return True, 'identity'
                elif re.match(r'^(测试|test|testing)$', question_lower, re.IGNORECASE):
                    return True, 'testing'
                else:
                    return True, 'default'
        
        # 检查查询长度是否过短（少于3个字符且不是中文）
        if len(question_lower) < 3 and not any('\u4e00' <= char <= '\u9fff' for char in question_lower):
            return True, 'default'
        
        return False, ''

    def _build_context(self, docs: List[LangChainDoc]) -> str:
        """将检索文档拼接为上下文字符串"""
        parts = []
        for i, doc in enumerate(docs, 1):
            filename = doc.metadata.get("filename", "未知文档")
            score = doc.metadata.get("similarity_score", 0)
            parts.append(
                f"【文档{i} — 来源: {filename} (相似度: {score:.2f})】\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    def _extract_sources(self, docs: List[LangChainDoc]) -> List[dict]:
        """提取来源信息"""
        return [
            {
                "document_name": doc.metadata.get("filename", "未知"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "content_snippet": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "similarity_score": doc.metadata.get("similarity_score", 0),
            }
            for doc in docs
        ]
