"""
文档管理接口
"""
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy.ext.asyncio import AsyncSession
from models.schemas import PageRequest, PageResponse, DocumentListResponse, Result
from services.document_service import DocumentService
from api.deps import get_db, get_vector_store, get_agent_engine, require_user, get_user_id
from core.vector_store import VectorStoreManager
from core.agent_engine import AgentEngine
from core.background import create_background_task

router = APIRouter(prefix="/documents", tags=["文档管理"])


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(require_user),
    db: AsyncSession = Depends(get_db),
    vs: VectorStoreManager = Depends(get_vector_store),
):
    """上传文档：文件保存+DB 记录即刻完成（无阻塞 I/O），解析 & 向量化后台异步执行"""
    service = DocumentService(vs)
    result = await service.upload(
        db, file,
        creator_id=get_user_id(user),
    )
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])

    doc_id = result["data"]["id"]
    create_background_task(service.process(doc_id), name=f"doc_process_{doc_id}")

    return Result.success(result["data"], result["message"])


@router.post("/upload/batch")
async def upload_batch(
    files: List[UploadFile] = File(...),
    user: dict = Depends(require_user),
    vs: VectorStoreManager = Depends(get_vector_store),
):
    """批量上传文档：逐个保存+建记录，解析 & 向量化后台并行执行"""
    service = DocumentService(vs)
    creator_id = get_user_id(user)
    results = []
    accepted = 0

    for f in files:
        try:
            content = await f.read()
        except Exception:
            results.append({"filename": f.filename, "success": False, "message": "读取文件失败"})
            continue

        result = await service.upload_bytes(content, f.filename, creator_id=creator_id)
        results.append(result)
        if result["success"]:
            accepted += 1
            create_background_task(service.process(result["data"]["id"]), name=f"doc_process_{result['data']['id']}")

    # 批量上传后触发 IDF 重建
    # 注意：rebuild_idf 已在 document_service.py 的 process() 中调用

    return Result.success({
        "total": len(files),
        "accepted": accepted,
        "results": results,
    })


@router.get("/list")
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    vs: VectorStoreManager = Depends(get_vector_store),
):
    """文档列表（分页）"""
    service = DocumentService(vs)
    result = await service.list_documents(db, PageRequest(page=page, page_size=page_size))
    return Result.success(result)


@router.get("/{doc_id}")
async def get_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    vs: VectorStoreManager = Depends(get_vector_store),
):
    """获取文档详情"""
    service = DocumentService(vs)
    doc = await service.get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return Result.success(doc)


@router.delete("/{doc_id}")
async def delete_document(
    doc_id: int,
    user: dict = Depends(require_user),
    db: AsyncSession = Depends(get_db),
    vs: VectorStoreManager = Depends(get_vector_store),
    agent: AgentEngine = Depends(get_agent_engine),
):
    """删除文档（包括向量数据）"""
    service = DocumentService(vs)
    result = await service.delete_document(db, doc_id)
    if not result["success"]:
        raise HTTPException(status_code=404, detail=result["message"])
    agent.invalidate_cache()
    
    # 文档删除后触发 IDF 重建
    # 注意：rebuild_idf 已在 document_service.py 的 delete_document() 中调用
    
    return Result.success(None, result["message"])


@router.get("/stats/overview")
async def get_stats(
    db: AsyncSession = Depends(get_db),
    vs: VectorStoreManager = Depends(get_vector_store),
):
    """知识库统计概览"""
    service = DocumentService(vs)
    result = await service.get_stats(db)
    return Result.success(result)
