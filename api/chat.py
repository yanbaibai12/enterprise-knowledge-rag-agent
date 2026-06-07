"""
对话接口 — 支持 Chat / RAG / Agent 三种模式
"""
import asyncio
import json
import time
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from models.schemas import ChatRequest, ChatResponse, Result, SearchResult
from services.chat_service import ChatService
from services.document_service import DocumentService
from core.rag_engine import RAGEngine
from core.agent_engine import AgentEngine
from core.vector_store import VectorStoreManager
from core.metrics import ttft_seconds
from api.deps import get_db, get_rag_engine, get_agent_engine, get_vector_store, get_current_user, get_user_id

router = APIRouter(tags=["对话问答"])


# ==================== RAG 对话 ====================

@router.post("/chat/rag")
async def chat_rag(
    req: ChatRequest,
    db: AsyncSession = Depends(get_db),
    rag: RAGEngine = Depends(get_rag_engine),
    user: dict = Depends(get_current_user),
):
    """RAG 增强问答（基于知识库检索）"""
    session = await ChatService.get_or_create_session(
        db, req.session_id,
        user_id=get_user_id(user),
    )

    if req.stream:
        async def generate():
            full_answer_parts = []
            t0 = time.perf_counter()
            first_token_received = False
            try:
                async for chunk, sources in rag.query_stream(req.message):
                    if not first_token_received:
                        ttft = time.perf_counter() - t0
                        ttft_seconds.labels(mode="rag").observe(ttft)
                        first_token_received = True
                    
                    full_answer_parts.append(chunk)
                    yield f"data: {json.dumps({'content': chunk, 'sources': sources if sources else []}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

                token_info = rag.last_tokens
                await ChatService.save_message(db, session.session_id, "user", req.message)
                await ChatService.save_message(
                    db, session.session_id, "assistant", "".join(full_answer_parts),
                    tokens_used=token_info.get("total_tokens", 0),
                    input_tokens=token_info.get("input_tokens", 0),
                    output_tokens=token_info.get("output_tokens", 0),
                    cost=token_info.get("cost", 0.0),
                    llm_model=token_info.get("model", ""),
                )
            except Exception as e:
                try:
                    await ChatService.save_message(db, session.session_id, "user", req.message)
                except Exception:
                    pass
                yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"X-Session-Id": session.session_id},
        )

    # 非流式 — 用 to_thread 避免阻塞事件循环
    answer, sources, token_info = await asyncio.to_thread(rag.query, req.message)

    await ChatService.save_message(db, session.session_id, "user", req.message)
    await ChatService.save_message(
        db, session.session_id, "assistant", answer,
        tokens_used=token_info["total_tokens"],
        input_tokens=token_info["input_tokens"],
        output_tokens=token_info["output_tokens"],
        cost=token_info["cost"],
        llm_model=token_info.get("model", ""),
    )

    return Result.success({
        "session_id": session.session_id,
        "answer": answer,
        "sources": sources,
        "tokens_used": token_info["total_tokens"],
        "input_tokens": token_info["input_tokens"],
        "output_tokens": token_info["output_tokens"],
        "cost": token_info["cost"],
        "model": token_info.get("model", ""),
    })


# ==================== Agent 对话 ====================

@router.post("/chat/agent")
async def chat_agent(
    req: ChatRequest,
    db: AsyncSession = Depends(get_db),
    agent: AgentEngine = Depends(get_agent_engine),
    user: dict = Depends(get_current_user),
):
    """Agent 智能对话（自动拆解任务、调用工具）"""
    session = await ChatService.get_or_create_session(
        db, req.session_id,
        user_id=get_user_id(user),
    )

    if req.stream:
        async def generate():
            full_answer_parts = []
            tool_calls_made = []
            tokens_used = 0
            input_tokens = 0
            output_tokens = 0
            cost = 0.0
            model = ""
            t0 = time.perf_counter()
            first_token_received = False
            try:
                async for event in agent.run_stream(req.message, session.session_id):
                    if event["type"] == "answer" and not first_token_received:
                        ttft = time.perf_counter() - t0
                        ttft_seconds.labels(mode="agent").observe(ttft)
                        first_token_received = True
                    
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    if event["type"] == "answer":
                        full_answer_parts.append(event["content"])
                    elif event["type"] == "tool_call":
                        tool_calls_made.append({
                            "tool_name": event.get("tool_name", ""),
                            "arguments": event.get("arguments", {}),
                        })
                    elif event["type"] == "done":
                        tokens_used = event.get("tokens_used", 0)
                        input_tokens = event.get("input_tokens", 0)
                        output_tokens = event.get("output_tokens", 0)
                        cost = event.get("cost", 0.0)
                        model = event.get("model", "")
                yield "data: [DONE]\n\n"

                full_answer = "".join(full_answer_parts)
                await ChatService.save_message(db, session.session_id, "user", req.message)
                if full_answer:
                    await ChatService.save_message(
                        db, session.session_id, "assistant", full_answer,
                        tool_calls=tool_calls_made if tool_calls_made else None,
                        tokens_used=tokens_used,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cost=cost,
                        llm_model=model,
                    )
            except Exception as e:
                try:
                    await ChatService.save_message(db, session.session_id, "user", req.message)
                except Exception:
                    pass
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"X-Session-Id": session.session_id},
        )

    # 非流式 — agent.run 本身就是 async，直接 await
    result = await agent.run(req.message, session.session_id)

    await ChatService.save_message(db, session.session_id, "user", req.message)
    await ChatService.save_message(
        db, session.session_id, "assistant", result["answer"],
        tool_calls=result.get("tool_calls"),
        tokens_used=result.get("tokens_used", 0),
        input_tokens=result.get("input_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        cost=result.get("cost", 0.0),
        llm_model=result.get("model", ""),
    )

    return Result.success({
        "session_id": session.session_id,
        "answer": result["answer"],
        "reasoning": result.get("reasoning", ""),
        "tool_calls": result.get("tool_calls", []),
        "tokens_used": result.get("tokens_used", 0),
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
        "cost": result.get("cost", 0.0),
        "model": result.get("model", ""),
    })


# ==================== 纯检索 ====================

@router.get("/chat/search")
async def search(
    query: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=20),
    rag: RAGEngine = Depends(get_rag_engine),
):
    """纯知识检索（不生成回答）"""
    results = rag.simple_search(query, top_k)
    return Result.success(results)


# ==================== 会话管理 ====================

@router.get("/chat/sessions")
async def list_sessions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    """获取会话列表"""
    result = await ChatService.list_sessions(
        db,
        user_id=get_user_id(user),
        page=page,
        page_size=page_size,
    )
    return Result.success(result)


@router.get("/chat/sessions/{session_id}/history")
async def get_history(
    session_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    """获取会话历史消息"""
    messages = await ChatService.get_chat_history(db, session_id, limit)
    return Result.success(messages)


@router.delete("/chat/sessions/{session_id}")
async def delete_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    agent: AgentEngine = Depends(get_agent_engine),
    user: dict = Depends(get_current_user),
):
    """删除会话"""
    ok = await ChatService.delete_session(db, session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在")
    # 同步清除 Agent 持久化状态
    await agent.clear_session(session_id)
    return Result.success(message="会话已删除")
