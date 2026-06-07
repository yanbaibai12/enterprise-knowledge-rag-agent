"""
核心链路集成测试：对话 & 检索
"""
from unittest.mock import patch, MagicMock
import pytest
from httpx import AsyncClient
from tests.conftest import register_user, login_and_get_token, auth_headers


class TestSearch:
    """纯知识检索"""

    @patch("core.rag_engine.RAGEngine.simple_search")
    async def test_search_returns_results(
        self, mock_search, client: AsyncClient,
    ):
        """检索返回结果列表"""
        mock_search.return_value = [
            {
                "document_name": "test.txt",
                "content": "匹配片段内容",
                "score": 0.85,
                "metadata": {"chunk_index": 0},
            },
        ]

        resp = await client.get("/chat/search?query=测试查询&top_k=3")
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert len(body["data"]) == 1
        assert body["data"][0]["document_name"] == "test.txt"
        assert body["data"][0]["score"] == 0.85

    async def test_search_missing_query(self, client: AsyncClient):
        """缺少 query 参数 — 返回 422"""
        resp = await client.get("/chat/search")
        assert resp.status_code == 422


class TestChatRAG:
    """RAG 对话"""

    @patch("core.rag_engine.RAGEngine.query")
    async def test_chat_rag_non_stream(self, mock_query, client: AsyncClient):
        """非流式 RAG 问答"""
        mock_query.return_value = (
            "这是基于知识库的回答。",
            [
                {
                    "document_name": "knowledge.txt",
                    "chunk_index": 0,
                    "content_snippet": "相关片段...",
                    "similarity_score": 0.92,
                },
            ],
            {
                "total_tokens": 150,
                "input_tokens": 50,
                "output_tokens": 100,
                "cost": 0.0,
                "model": "qwen2.5:7b",
            },
        )

        resp = await client.post("/chat/rag", json={
            "message": "什么是 RAG？",
            "stream": False,
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        data = body["data"]
        assert "session_id" in data
        assert data["answer"] == "这是基于知识库的回答。"
        assert len(data["sources"]) == 1
        assert data["tokens_used"] == 150


class TestChatSessions:
    """会话管理"""

    @patch("core.rag_engine.RAGEngine.query")
    async def test_list_sessions(self, mock_query, client: AsyncClient):
        """获取会话列表"""
        mock_query.return_value = (
            "answer", [], {"total_tokens": 10, "input_tokens": 5,
                           "output_tokens": 5, "cost": 0.0, "model": "test"},
        )

        # 先发起一次对话以创建会话
        await client.post("/chat/rag", json={
            "message": "Hello",
            "stream": False,
        })

        resp = await client.get("/chat/sessions?page=1&page_size=10")
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["total"] >= 1

    @patch("core.rag_engine.RAGEngine.query")
    async def test_get_history(self, mock_query, client: AsyncClient):
        """获取会话历史"""
        mock_query.return_value = (
            "answer", [], {"total_tokens": 10, "input_tokens": 5,
                           "output_tokens": 5, "cost": 0.0, "model": "test"},
        )

        chat_resp = await client.post("/chat/rag", json={
            "message": "History test",
            "stream": False,
        })
        session_id = chat_resp.json()["data"]["session_id"]

        resp = await client.get(f"/chat/sessions/{session_id}/history")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["data"]) >= 2  # user + assistant

    @patch("core.rag_engine.RAGEngine.query")
    @patch("core.agent_engine.AgentEngine.clear_session")
    async def test_delete_session(self, mock_clear, mock_query, client: AsyncClient):
        """删除会话"""
        mock_query.return_value = (
            "answer", [], {"total_tokens": 10, "input_tokens": 5,
                           "output_tokens": 5, "cost": 0.0, "model": "test"},
        )
        mock_clear.return_value = None

        chat_resp = await client.post("/chat/rag", json={
            "message": "Delete test",
            "stream": False,
        })
        session_id = chat_resp.json()["data"]["session_id"]

        resp = await client.delete(f"/chat/sessions/{session_id}")
        assert resp.status_code == 200
