"""
Agent 引擎 — 基于 LangChain / LangGraph 的智能体
实现意图识别 → 任务规划 → 工具调用 → 结果整合
"""
import json
import time
import logging
import functools
from typing import List, Optional, AsyncIterator
from langchain_core.tools import tool
from langchain_core.messages import messages_to_dict, messages_from_dict
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from config.settings import settings
from core.llm_factory import create_chat_model, extract_token_usage, calculate_cost, get_llm_model_name
from core.vector_store import VectorStoreManager
from core.rag_engine import RAGEngine
from core.redis_checkpointer import AsyncRedisSaver

logger = logging.getLogger(__name__)


# ==================== Agent Prompt ====================

AGENT_SYSTEM_PROMPT = """你是一个企业知识库智能助手，具备以下能力：

1. **文档检索** — 从企业知识库中检索相关文档内容
2. **内容总结** — 对检索到的长文档进行精炼总结
3. **数据统计** — 回答关于文档数量、类型等统计问题
4. **对比分析** — 比较多份文档的内容差异

规则：
- 复杂问题先检索再分析，不要凭空回答
- 如果检索结果为"无相关文档"，如实告知用户
- 回答末尾附上信息来源
- 使用中文回答

当前可用的知识库信息：
{knowledge_info}
"""


# ==================== 工具定义 ====================

class AgentTools:
    """Agent 可用工具集 — 全部异步，避免 Tool 内 LLM 调用阻塞事件循环"""

    def __init__(self, rag_engine: RAGEngine, vector_store: VectorStoreManager):
        self.rag_engine = rag_engine
        self.vector_store = vector_store

    async def search_knowledge(self, query: str) -> str:
        """在知识库中检索文档内容。query: 要检索的问题或关键词。"""
        docs = self.vector_store.hybrid_search(query)
        if not docs:
            return "[检索结果] 无相关文档"

        results = []
        for i, doc in enumerate(docs, 1):
            filename = doc.metadata.get("filename", "未知")
            score = doc.metadata.get("similarity_score", 0)
            results.append(
                f"--- 文档{i}: {filename} (相关度: {score:.2f}) ---\n{doc.page_content}"
            )
        return "\n\n".join(results)

    async def summarize_document(self, doc_name: str) -> str:
        """总结指定文档的内容。doc_name: 文档完整名称或关键词。"""
        docs = self.vector_store.hybrid_search(doc_name, top_k=20)
        if not docs:
            return f"[总结失败] 未找到与 '{doc_name}' 相关的文档"

        full_text = "\n".join([d.page_content for d in docs])
        if len(full_text) > 4000:
            full_text = full_text[:4000] + "\n...(内容过长已截断)"

        llm = create_chat_model()
        response = await llm.ainvoke(
            f"请用 3-5 句话总结以下文档的核心内容：\n\n{full_text}"
        )
        return f"[文档总结 - {doc_name}]\n{response.content}"

    async def get_knowledge_stats(self) -> str:
        """获取知识库统计信息（文档数量、类型分布等）"""
        stats = self.vector_store.get_collection_stats()
        return (
            f"[知识库统计]\n"
            f"- 向量总数: {stats['total_vectors']}\n"
            f"- 集合名称: {stats['collection_name']}"
        )

    async def compare_documents(self, query: str) -> str:
        """比较多个文档中关于某主题的内容差异。query: 要比较的主题。"""
        docs = self.vector_store.hybrid_search(query, top_k=10)
        if len(docs) < 2:
            return "[对比失败] 需要至少两个相关文档片段才能对比"

        by_doc: dict = {}
        for doc in docs:
            fname = doc.metadata.get("filename", "未知")
            by_doc.setdefault(fname, []).append(doc.page_content)

        doc_texts = "\n---\n".join([
            f"【{name}】\n" + " ".join(contents[:2])
            for name, contents in by_doc.items()
        ])

        llm = create_chat_model()
        response = await llm.ainvoke(
            f"请比较以下文档中关于 '{query}' 的内容，列出异同点：\n\n{doc_texts}"
        )
        return f"[对比分析 - {query}]\n{response.content}"


# ==================== Agent Engine ====================

class AgentEngine:
    """LangGraph ReAct Agent 引擎，支持 Redis 持久化会话 + Agent 缓存"""

    _AGENT_CACHE_TTL = 300  # 缓存 5 分钟后重建

    def __init__(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreManager,
        redis_client=None,
    ):
        self.rag_engine = rag_engine
        self.vector_store = vector_store
        self.tools_helper = AgentTools(rag_engine, vector_store)

        self._tools = [
            self._create_tool("search_knowledge", self.tools_helper.search_knowledge),
            self._create_tool("summarize_document", self.tools_helper.summarize_document),
            self._create_tool("get_knowledge_stats", self.tools_helper.get_knowledge_stats),
            self._create_tool("compare_documents", self.tools_helper.compare_documents),
        ]

        if redis_client is not None:
            self._checkpointer = AsyncRedisSaver(redis_client)
            logger.info("AgentEngine using AsyncRedisSaver (JSON + Redis)")
        else:
            self._checkpointer = MemorySaver()
            logger.warning("AgentEngine using MemorySaver (no Redis — state lost on restart)")

        # Agent 缓存
        self._cached_agent = None
        self._agent_built_at: float = 0

    def _create_tool(self, name: str, func, description: str = ""):
        @functools.wraps(func)
        async def _wrapper(*args, **kwargs) -> str:
            try:
                return await func(*args, **kwargs)
            except (ValueError, KeyError, TypeError, ConnectionError) as e:
                logger.warning("Tool %s failed: %s", name, e)
                return f"[{name} 执行错误] {str(e)}"

        _wrapper.__name__ = name
        if not _wrapper.__doc__:
            _wrapper.__doc__ = description or f"调用 {name} 工具"

        return tool(name)(_wrapper)

    async def _get_agent(self):
        """获取缓存的 Agent 实例，TTL 过期后自动重建"""
        now = time.time()
        if self._cached_agent is None or (now - self._agent_built_at) > self._AGENT_CACHE_TTL:
            llm = create_chat_model()
            stats = await self.tools_helper.get_knowledge_stats()
            self._cached_agent = create_react_agent(
                model=llm,
                tools=self._tools,
                checkpointer=self._checkpointer,
                state_modifier=AGENT_SYSTEM_PROMPT.format(knowledge_info=stats),
            )
            self._agent_built_at = now
            logger.debug("Agent rebuilt (cache miss)")
        return self._cached_agent

    def invalidate_cache(self):
        """强制下次调用时重建 Agent（文档变更后调用）"""
        self._cached_agent = None
        self._agent_built_at = 0
        logger.info("Agent cache invalidated")

    async def run(
        self,
        message: str,
        session_id: str = "default",
    ) -> dict:
        """运行 Agent 对话，失败时降级为 RAG"""
        agent = await self._get_agent()
        config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": settings.AGENT_MAX_ITERATIONS,
        }

        try:
            result = await agent.ainvoke(
                {"messages": [("user", message)]},
                config=config,
            )

            messages = result.get("messages", [])
            answer = ""
            tool_calls = []
            total_tokens = 0
            total_input = 0
            total_output = 0

            for msg in messages:
                if hasattr(msg, "content") and msg.content:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_calls.append({
                                "tool_name": tc.get("name", "unknown"),
                                "arguments": tc.get("args", {}),
                                "success": True,
                            })
                    elif msg.type == "ai":
                        answer = msg.content
                        token_info = extract_token_usage(msg)
                        total_input += token_info["input_tokens"]
                        total_output += token_info["output_tokens"]
                        total_tokens += token_info["total_tokens"]

            cost = calculate_cost(total_input, total_output)
            logger.debug("Agent run tokens: total=%d input=%d output=%d cost=%.6f",
                         total_tokens, total_input, total_output, cost)
            return {
                "answer": answer or "处理完成",
                "tool_calls": tool_calls,
                "reasoning": "",
                "tokens_used": total_tokens,
                "input_tokens": total_input,
                "output_tokens": total_output,
                "cost": cost,
                "model": get_llm_model_name(),
            }

        except GraphRecursionError as e:
            logger.warning(
                "Agent hit recursion limit (%d) for session=%s — falling back to RAG",
                settings.AGENT_MAX_ITERATIONS, session_id,
            )
            try:
                fallback_answer, sources, fallback_tokens = self.rag_engine.query(message)
                return {
                    "answer": fallback_answer,
                    "tool_calls": [],
                    "reasoning": f"Agent 执行步数超限（{settings.AGENT_MAX_ITERATIONS}步），已降级为知识库检索回答",
                    "tokens_used": fallback_tokens.get("total_tokens", 0),
                    "input_tokens": fallback_tokens.get("input_tokens", 0),
                    "output_tokens": fallback_tokens.get("output_tokens", 0),
                    "cost": fallback_tokens.get("cost", 0.0),
                    "model": fallback_tokens.get("model", ""),
                }
            except Exception as e2:
                logger.error("RAG fallback also failed for session=%s: %s", session_id, e2)
                return {
                    "answer": "抱歉，当前服务暂时不可用，请稍后再试。",
                    "tool_calls": [],
                    "reasoning": f"Agent 与 RAG 均不可用: {str(e2)[:80]}",
                    "tokens_used": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost": 0.0,
                    "model": "",
                }

        except Exception as e:
            logger.error("Agent run error for session=%s: %s — falling back to RAG", session_id, e)
            try:
                fallback_answer, sources, fallback_tokens = self.rag_engine.query(message)
                return {
                    "answer": fallback_answer,
                    "tool_calls": [],
                    "reasoning": f"Agent 执行异常（{str(e)[:80]}），已降级为知识库检索回答",
                    "tokens_used": fallback_tokens.get("total_tokens", 0),
                    "input_tokens": fallback_tokens.get("input_tokens", 0),
                    "output_tokens": fallback_tokens.get("output_tokens", 0),
                    "cost": fallback_tokens.get("cost", 0.0),
                    "model": fallback_tokens.get("model", ""),
                }
            except Exception as e2:
                logger.error("RAG fallback also failed for session=%s: %s", session_id, e2)
                return {
                    "answer": "抱歉，当前服务暂时不可用，请稍后再试。",
                    "tool_calls": [],
                    "reasoning": f"Agent 与 RAG 均不可用: {str(e2)[:80]}",
                    "tokens_used": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost": 0.0,
                    "model": "",
                }

    async def run_stream(
        self,
        message: str,
        session_id: str = "default",
    ) -> AsyncIterator[dict]:
        """流式运行 Agent，失败时降级为流式 RAG"""
        agent = await self._get_agent()
        config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": settings.AGENT_MAX_ITERATIONS,
        }

        try:
            total_tokens = 0
            total_input = 0
            total_output = 0
            async for event in agent.astream_events(
                {"messages": [("user", message)]},
                config=config,
                version="v2",
            ):
                kind = event.get("event", "")

                if kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk", {})
                    if hasattr(chunk, "content") and chunk.content:
                        yield {"type": "answer", "content": chunk.content}

                elif kind == "on_chat_model_end":
                    output = event.get("data", {}).get("output")
                    if output:
                        token_info = extract_token_usage(output)
                        total_input += token_info["input_tokens"]
                        total_output += token_info["output_tokens"]
                        total_tokens += token_info["total_tokens"]

                elif kind == "on_tool_start":
                    tool_name = event.get("name", "")
                    tool_input = event.get("data", {}).get("input", {})
                    yield {
                        "type": "tool_call",
                        "content": f"正在调用工具: {tool_name}",
                        "tool_name": tool_name,
                        "arguments": tool_input,
                    }

                elif kind == "on_tool_end":
                    output = event.get("data", {}).get("output", "")
                    yield {
                        "type": "tool_result",
                        "content": str(output)[:200],
                    }

            cost = calculate_cost(total_input, total_output)
            logger.debug("Agent stream tokens: total=%d input=%d output=%d cost=%.6f",
                         total_tokens, total_input, total_output, cost)
            yield {
                "type": "done",
                "content": "",
                "tokens_used": total_tokens,
                "input_tokens": total_input,
                "output_tokens": total_output,
                "cost": cost,
                "model": get_llm_model_name(),
            }

        except GraphRecursionError as e:
            logger.warning(
                "Agent stream hit recursion limit (%d) for session=%s — falling back to RAG",
                settings.AGENT_MAX_ITERATIONS, session_id,
            )
            yield {"type": "thinking", "content": f"Agent 执行步数超限（{settings.AGENT_MAX_ITERATIONS}步），降级为 RAG 检索..."}
            fallback_ok = True
            try:
                async for chunk, sources in self.rag_engine.query_stream(message):
                    yield {"type": "answer", "content": chunk}
            except Exception as e2:
                fallback_ok = False
                logger.error("RAG stream fallback also failed for session=%s: %s", session_id, e2)
                yield {"type": "answer", "content": "抱歉，当前服务暂时不可用，请稍后再试。"}

            if fallback_ok:
                tokens = self.rag_engine.last_tokens
                yield {
                    "type": "done", "content": "",
                    "tokens_used": tokens.get("total_tokens", 0),
                    "input_tokens": tokens.get("input_tokens", 0),
                    "output_tokens": tokens.get("output_tokens", 0),
                    "cost": tokens.get("cost", 0.0),
                    "model": tokens.get("model", ""),
                }
            else:
                yield {"type": "done", "content": ""}

        except Exception as e:
            logger.error("Agent stream error for session=%s: %s — falling back to RAG", session_id, e)
            yield {"type": "thinking", "content": "Agent 执行异常，降级为 RAG 检索..."}
            fallback_ok = True
            try:
                async for chunk, sources in self.rag_engine.query_stream(message):
                    yield {"type": "answer", "content": chunk}
            except Exception as e2:
                fallback_ok = False
                logger.error("RAG stream fallback also failed for session=%s: %s", session_id, e2)
                yield {"type": "answer", "content": "抱歉，当前服务暂时不可用，请稍后再试。"}

            if fallback_ok:
                tokens = self.rag_engine.last_tokens
                yield {
                    "type": "done", "content": "",
                    "tokens_used": tokens.get("total_tokens", 0),
                    "input_tokens": tokens.get("input_tokens", 0),
                    "output_tokens": tokens.get("output_tokens", 0),
                    "cost": tokens.get("cost", 0.0),
                    "model": tokens.get("model", ""),
                }
            else:
                yield {"type": "done", "content": ""}

    async def clear_session(self, session_id: str):
        """清除指定会话的持久化状态（Redis / MemorySaver）"""
        if hasattr(self._checkpointer, 'adelete_thread'):
            await self._checkpointer.adelete_thread(session_id)
        logger.info("Agent session cleared: %s", session_id)
