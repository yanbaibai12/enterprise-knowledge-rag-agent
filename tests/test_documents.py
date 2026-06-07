"""
核心链路集成测试：文档管理层
验证文档 CRUD 链路

注：通过 autouse fixture 将 DocumentService.process mock 为 no-op，
避免后台任务使用独立 SQLite 连接与测试主连接并发写冲突。
测试仅验证上传响应（status=UPLOADED）。
"""
import io
from unittest.mock import patch, AsyncMock, MagicMock
import pytest
from httpx import AsyncClient
from tests.conftest import register_user, login_and_get_token, auth_headers


@pytest.fixture(autouse=True)
def _mock_process():
    """mock 后台处理为 no-op，防止 SQLite 并发写冲突"""
    with patch("services.document_service.DocumentService.process", new_callable=AsyncMock):
        yield


class TestDocumentUpload:
    """文档上传"""

    async def test_upload_success(self, client: AsyncClient):
        """上传 .txt 文件 — 立即返回 status=UPLOADED"""
        await register_user(client, "docuser", "pass123456")
        token = await login_and_get_token(client, "docuser", "pass123456")

        file_content = io.BytesIO(b"This is a test document content for upload.")
        resp = await client.post(
            "/documents/upload",
            files={"file": ("test.txt", file_content, "text/plain")},
            headers=auth_headers(token),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert body["data"]["filename"] == "test.txt"
        assert body["data"]["status"] == "UPLOADED"

    async def test_upload_without_auth(self, client: AsyncClient):
        """未登录上传 — 返回 401"""
        file_content = io.BytesIO(b"test content")
        resp = await client.post(
            "/documents/upload",
            files={"file": ("test.txt", file_content, "text/plain")},
        )
        assert resp.status_code == 401

    async def test_upload_invalid_extension(self, client: AsyncClient):
        """上传不支持的文件类型 — 返回 400"""
        await register_user(client, "extuser", "pass123456")
        token = await login_and_get_token(client, "extuser", "pass123456")

        file_content = io.BytesIO(b"binary content")
        resp = await client.post(
            "/documents/upload",
            files={"file": ("image.png", file_content, "image/png")},
            headers=auth_headers(token),
        )
        assert resp.status_code == 400


class TestDocumentList:
    """文档列表 & 详情"""

    @patch("services.document_service.DocumentParser")
    @patch("core.vector_store.VectorStoreManager.add_documents")
    async def test_list_documents_pagination(
        self, mock_add_docs, mock_parser, client: AsyncClient,
    ):
        """文档列表 — 分页查询"""
        await register_user(client, "listuser", "pass123456")
        token = await login_and_get_token(client, "listuser", "pass123456")

        mock_parser.parse = AsyncMock(return_value=[
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])
        mock_add_docs.return_value = (1, [
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])

        for i in range(2):
            content = io.BytesIO(f"Document {i} content".encode())
            await client.post(
                "/documents/upload",
                files={"file": (f"doc_{i}.txt", content, "text/plain")},
                headers=auth_headers(token),
            )

        resp = await client.get("/documents/list?page=1&page_size=10")
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["total"] == 2
        assert len(body["data"]["items"]) == 2

    @patch("services.document_service.DocumentParser")
    @patch("core.vector_store.VectorStoreManager.add_documents")
    async def test_get_document_detail(
        self, mock_add_docs, mock_parser, client: AsyncClient,
    ):
        """获取单个文档详情"""
        await register_user(client, "detailuser", "pass123456")
        token = await login_and_get_token(client, "detailuser", "pass123456")

        mock_parser.parse = AsyncMock(return_value=[
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])
        mock_add_docs.return_value = (1, [
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])

        content = io.BytesIO(b"Detail document content")
        upload_resp = await client.post(
            "/documents/upload",
            files={"file": ("detail.txt", content, "text/plain")},
            headers=auth_headers(token),
        )
        doc_id = upload_resp.json()["data"]["id"]

        resp = await client.get(f"/documents/{doc_id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["filename"] == "detail.txt"

    async def test_get_document_not_found(self, client: AsyncClient):
        """文档不存在 — 返回 404"""
        resp = await client.get("/documents/99999")
        assert resp.status_code == 404


class TestDocumentDelete:
    """文档删除"""

    @patch("services.document_service.DocumentParser")
    @patch("core.vector_store.VectorStoreManager.add_documents")
    @patch("core.vector_store.VectorStoreManager.delete_by_document_id")
    async def test_delete_document(
        self, mock_delete, mock_add_docs, mock_parser, client: AsyncClient,
    ):
        """删除文档 — 成功"""
        await register_user(client, "deluser", "pass123456")
        token = await login_and_get_token(client, "deluser", "pass123456")

        mock_parser.parse = AsyncMock(return_value=[
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])
        mock_add_docs.return_value = (1, [
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])

        content = io.BytesIO(b"Document to delete")
        upload_resp = await client.post(
            "/documents/upload",
            files={"file": ("delete_me.txt", content, "text/plain")},
            headers=auth_headers(token),
        )
        doc_id = upload_resp.json()["data"]["id"]

        resp = await client.delete(
            f"/documents/{doc_id}",
            headers=auth_headers(token),
        )
        assert resp.status_code == 200

        resp2 = await client.get(f"/documents/{doc_id}")
        assert resp2.status_code == 404


class TestDocumentStats:
    """知识库统计"""

    @patch("services.document_service.DocumentParser")
    @patch("core.vector_store.VectorStoreManager.add_documents")
    @patch("core.vector_store.VectorStoreManager.get_collection_stats")
    async def test_stats_overview(
        self, mock_stats, mock_add_docs, mock_parser, client: AsyncClient,
    ):
        """知识库统计概览"""
        mock_parser.parse = AsyncMock(return_value=[
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])
        mock_add_docs.return_value = (1, [
            MagicMock(page_content="chunk", metadata={"chunk_index": 0}),
        ])
        mock_stats.return_value = {"vectors_count": 1}

        resp = await client.get("/documents/stats/overview")
        assert resp.status_code == 200
        body = resp.json()
        assert "document_count" in body["data"]
        assert "chunk_count" in body["data"]
        assert "total_size_mb" in body["data"]
