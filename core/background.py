"""
后台任务管理 — 替换裸 asyncio.create_task
提供任务生命周期追踪、异常记录、启动恢复
"""
import asyncio
import logging
from typing import Set, Coroutine

logger = logging.getLogger(__name__)

# 跟踪所有活跃的后台任务
_bg_tasks: Set[asyncio.Task] = set()


def create_background_task(coro: Coroutine, name: str = "bg_task") -> asyncio.Task:
    """创建后台任务，自动追踪生命周期并记录异常"""
    async def _wrapper():
        try:
            await coro
        except Exception:
            logger.exception("Background task '%s' failed", name)

    task = asyncio.create_task(_wrapper(), name=name)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return task


async def recover_stuck_documents() -> int:
    """
    启动恢复：查找处于非终态（UPLOADED/PARSING/VECTORIZING）的文档并重新处理

    适用场景：服务在处理文档过程中异常重启，导致文档卡在中间状态。
    返回恢复的文档数量。
    """
    try:
        from api.deps import AsyncSessionLocal
        from models.database import Document, DocumentStatus
        from sqlalchemy import select

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Document).where(Document.status.in_([
                    DocumentStatus.UPLOADED.value,
                    DocumentStatus.PARSING.value,
                    DocumentStatus.VECTORIZING.value,
                ]))
            )
            stuck_docs = result.scalars().all()

            if not stuck_docs:
                logger.debug("No stuck documents found on startup")
                return 0

            logger.info("Found %d stuck document(s), starting recovery...", len(stuck_docs))

            from services.document_service import DocumentService
            from api.deps import get_vector_store

            vs = get_vector_store()
            service = DocumentService(vs)

            recovered = 0
            for doc in stuck_docs:
                logger.info("Recovering document id=%d filename=%s status=%s",
                            doc.id, doc.filename, doc.status)
                try:
                    await service.process(doc.id)
                    recovered += 1
                except Exception:
                    logger.exception("Recovery failed for document id=%d", doc.id)

            logger.info("Document recovery complete: %d/%d succeeded", recovered, len(stuck_docs))
            return recovered

    except Exception:
        logger.exception("Document recovery task failed")
        return 0


async def rebuild_idf() -> None:
    """
    重建自定义 IDF 文件
    
    适用场景：文档增删后，需要重新计算 IDF 以保持关键词提取的准确性。
    """
    try:
        from api.deps import get_vector_store
        vs = get_vector_store()
        vs._build_custom_idf(force=True)
        logger.info("IDF rebuild completed")
    except Exception:
        logger.exception("IDF rebuild task failed")
