"""
文档管理服务
"""
import os
import asyncio
import uuid
import logging
from typing import List, Optional
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import UploadFile
from config.settings import settings
from models.database import Document, DocumentChunk, DocumentStatus, User, Session
from models.schemas import PageRequest
from core.document_parser import DocumentParser
from core.vector_store import VectorStoreManager, _make_uuid

logger = logging.getLogger(__name__)


def _write_file(path: str, content: bytes) -> None:
    """同步写文件，供 run_in_executor 使用"""
    with open(path, "wb") as f:
        f.write(content)


class DocumentService:

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store

    async def upload(
        self,
        db: AsyncSession,
        file: UploadFile,
        creator_id: Optional[int] = None,
    ) -> dict:
        """上传文档：保存文件 + 创建数据库记录，文件 I/O 通过 executor 执行不阻塞事件循环"""
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            return {"success": False, "message": f"不支持的文件类型: {ext}"}

        content = await file.read()
        if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            return {"success": False, "message": f"文件大小超过限制 ({settings.MAX_UPLOAD_SIZE_MB}MB)"}

        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        save_name = f"{uuid.uuid4().hex}{ext}"
        save_path = os.path.join(settings.UPLOAD_DIR, save_name)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_file, save_path, content)

        doc = Document(
            filename=file.filename or save_name,
            file_type=ext,
            file_size=len(content),
            file_path=save_path,
            status=DocumentStatus.UPLOADED.value,
            creator_id=creator_id,
        )
        db.add(doc)
        await db.commit()
        await db.refresh(doc)

        return {
            "success": True,
            "message": "文档已上传，正在后台处理中",
            "data": {
                "id": doc.id,
                "filename": doc.filename,
                "chunk_count": 0,
                "file_size": doc.file_size,
                "status": doc.status,
            },
        }

    async def upload_bytes(
        self,
        content: bytes,
        filename: str,
        creator_id: Optional[int] = None,
    ) -> dict:
        """上传文档（bytes 版本，用于批量上传）：保存文件 + 创建记录，文件 I/O 通过 executor 执行"""
        from api.deps import AsyncSessionLocal

        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            return {"success": False, "message": f"不支持的文件类型: {ext}", "filename": filename}
        if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            return {"success": False, "message": f"文件大小超过限制 ({settings.MAX_UPLOAD_SIZE_MB}MB)", "filename": filename}

        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        save_name = f"{uuid.uuid4().hex}{ext}"
        save_path = os.path.join(settings.UPLOAD_DIR, save_name)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_file, save_path, content)

        async with AsyncSessionLocal() as db:
            doc = Document(
                filename=filename or save_name,
                file_type=ext,
                file_size=len(content),
                file_path=save_path,
                status=DocumentStatus.UPLOADED.value,
                creator_id=creator_id,
            )
            db.add(doc)
            await db.commit()
            await db.refresh(doc)
            doc_id = doc.id

        return {
            "success": True,
            "message": "文档已上传，正在后台处理中",
            "data": {
                "id": doc_id,
                "filename": doc.filename,
                "chunk_count": 0,
                "file_size": doc.file_size,
                "status": doc.status,
            },
        }

    async def process(self, doc_id: int) -> None:
        """后台处理：解析文档 → 向量化 → 写入分块记录 → 标记 READY / FAILED"""
        from api.deps import AsyncSessionLocal

        async with AsyncSessionLocal() as db:
            try:
                result = await db.execute(select(Document).where(Document.id == doc_id))
                doc = result.scalar_one()

                file_path = doc.file_path
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"文件不存在: {file_path}")

                # 解析文档（CPU 密集型，run_in_executor 执行）
                doc.status = DocumentStatus.PARSING.value
                await db.commit()
                parsed_docs = await DocumentParser.parse(file_path)

                # 向量化（CPU 密集型，run_in_executor 执行）
                doc.status = DocumentStatus.VECTORIZING.value
                await db.commit()
                loop = asyncio.get_running_loop()
                chunk_count, actual_chunks = await loop.run_in_executor(
                    None,
                    self.vector_store.add_documents,
                    parsed_docs, doc.id, doc.filename,
                )

                # 保存分块记录
                for chunk in actual_chunks:
                    db.add(DocumentChunk(
                        document_id=doc.id,
                        chunk_index=chunk.metadata.get("chunk_index", 0),
                        content=chunk.page_content,
                        char_count=len(chunk.page_content),
                        metadata_json=chunk.metadata,
                        vector_id=_make_uuid(doc.id, chunk.metadata.get('chunk_index', 0)),
                    ))

                doc.chunk_count = chunk_count
                doc.status = DocumentStatus.READY.value
                await db.commit()

                # 文档就绪后刷新 Agent 缓存
                try:
                    from api.deps import get_agent_engine
                    get_agent_engine().invalidate_cache()
                except Exception:
                    pass

                logger.info("Document %d processed: %d chunks, status=%s", doc_id, chunk_count, doc.status)
                
                # 文档处理完成后重建IDF
                try:
                    from core.background import rebuild_idf
                    await rebuild_idf()
                except Exception as e:
                    logger.warning("IDF rebuild after document processing failed: %s", e)

            except Exception as e:
                logger.error("Document %d processing failed: %s", doc_id, e)
                try:
                    await db.rollback()
                    # 重新查询并标记失败
                    result2 = await db.execute(select(Document).where(Document.id == doc_id))
                    fail_doc = result2.scalar_one_or_none()
                    if fail_doc:
                        fail_doc.status = DocumentStatus.FAILED.value
                        await db.commit()
                except Exception as inner_e:
                    logger.error("Failed to mark document %d as FAILED: %s", doc_id, inner_e)

    async def list_documents(
        self, db: AsyncSession, req: PageRequest
    ) -> dict:
        """分页查询文档列表"""
        offset = (req.page - 1) * req.page_size

        total_result = await db.execute(select(func.count(Document.id)))
        total = total_result.scalar()

        result = await db.execute(
            select(Document)
            .order_by(Document.created_at.desc())
            .offset(offset)
            .limit(req.page_size)
        )
        docs = result.scalars().all()

        return {
            "total": total,
            "page": req.page,
            "page_size": req.page_size,
            "items": [
                {
                    "id": d.id,
                    "filename": d.filename,
                    "file_type": d.file_type,
                    "file_size": d.file_size,
                    "status": d.status,
                    "chunk_count": d.chunk_count,
                    "description": d.description,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                    "updated_at": d.updated_at.isoformat() if d.updated_at else None,
                }
                for d in docs
            ],
        }

    async def get_document(self, db: AsyncSession, doc_id: int) -> Optional[dict]:
        """获取单个文档详情"""
        result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = result.scalar_one_or_none()
        if not doc:
            return None

        return {
            "id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "file_size": doc.file_size,
            "status": doc.status,
            "chunk_count": doc.chunk_count,
            "description": doc.description,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
            "updated_at": doc.updated_at.isoformat() if doc.updated_at else None,
        }

    async def delete_document(self, db: AsyncSession, doc_id: int) -> dict:
        """删除文档及其向量数据"""
        result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = result.scalar_one_or_none()
        if not doc:
            return {"success": False, "message": "文档不存在"}

        # 删除向量数据
        try:
            self.vector_store.delete_by_document_id(doc_id)
        except Exception:
            pass  # 向量删除失败不影响数据库删除

        # 删除文件
        if doc.file_path and os.path.exists(doc.file_path):
            os.remove(doc.file_path)

        # 删除数据库记录（级联删除 chunks）
        await db.delete(doc)
        await db.commit()
        
        # 文档删除后重建IDF
        try:
            from core.background import rebuild_idf
            await rebuild_idf()
        except Exception as e:
            logger.warning("IDF rebuild after document deletion failed: %s", e)

        return {"success": True, "message": "文档已删除"}

    async def get_stats(self, db: AsyncSession) -> dict:
        """获取知识库统计（含用户数、对话次数）"""
        total_result = await db.execute(select(func.count(Document.id)))
        total = total_result.scalar()

        chunk_result = await db.execute(select(func.sum(Document.chunk_count)))
        total_chunks = chunk_result.scalar() or 0

        size_result = await db.execute(select(func.sum(Document.file_size)))
        total_size = size_result.scalar() or 0

        # 按状态分布
        status_result = await db.execute(
            select(Document.status, func.count(Document.id)).group_by(Document.status)
        )
        status_dist = {row[0]: row[1] for row in status_result.all()}

        vector_stats = self.vector_store.get_collection_stats()

        # 注册用户数
        user_count_result = await db.execute(select(func.count(User.id)))
        user_count = user_count_result.scalar() or 0

        # 对话次数（所有 session 的 message_count 之和）
        chat_count_result = await db.execute(select(func.sum(Session.message_count)))
        chat_count = chat_count_result.scalar() or 0

        return {
            "document_count": total,
            "chunk_count": total_chunks,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "status_distribution": status_dist,
            "vector_stats": vector_stats,
            "user_count": user_count,
            "chat_count": chat_count,
        }
