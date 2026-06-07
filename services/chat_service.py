"""
对话服务 — Chat / RAG / Agent 入口
"""
import uuid
from typing import AsyncIterator
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from models.database import Session, Message
from config.settings import settings


class ChatService:
    """对话管理服务"""

    @staticmethod
    async def get_or_create_session(
        db: AsyncSession,
        session_id: str = None,
        user_id: int = None,
    ) -> Session:
        """获取或创建会话"""
        if session_id:
            result = await db.execute(
                select(Session).where(Session.session_id == session_id)
            )
            session = result.scalar_one_or_none()
            if session:
                return session

        # 新建会话
        sid = uuid.uuid4().hex[:16]
        session = Session(
            session_id=sid,
            user_id=user_id,
            title="新对话",
            message_count=0,
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return session

    @staticmethod
    async def save_message(
        db: AsyncSession,
        session_id: str,
        role: str,
        content: str,
        tokens_used: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: float = 0.0,
        llm_model: str = None,
        tool_calls: list = None,
    ) -> None:
        """保存消息到数据库"""
        message = Message(
            session_id=session_id,
            role=role,
            content=content,
            tokens_used=tokens_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            llm_model=llm_model,
            tool_calls_json=tool_calls,
        )
        db.add(message)

        # 更新会话计数
        await db.execute(
            update(Session)
            .where(Session.session_id == session_id)
            .values(message_count=Session.message_count + 1)
        )

        # 自动设置会话标题（取用户第一条消息前20字）
        if role == "user":
            result = await db.execute(
                select(Session).where(Session.session_id == session_id)
            )
            session = result.scalar_one()
            if session.title == "新对话":
                session.title = content[:20] + ("..." if len(content) > 20 else "")

        await db.commit()

    @staticmethod
    async def get_chat_history(
        db: AsyncSession,
        session_id: str,
        limit: int = 20,
    ) -> list:
        """获取对话历史"""
        result = await db.execute(
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        messages = result.scalars().all()
        return [
            {
                "role": m.role,
                "content": m.content,
                "tokens_used": m.tokens_used,
                "input_tokens": m.input_tokens,
                "output_tokens": m.output_tokens,
                "cost": m.cost,
                "llm_model": m.llm_model,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in reversed(messages)  # 按时间正序返回
        ]

    @staticmethod
    async def list_sessions(
        db: AsyncSession,
        user_id: int = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict:
        """分页查询会话列表"""
        offset = (page - 1) * page_size

        from sqlalchemy import func

        query = select(Session)
        count_query = select(func.count(Session.id))
        if user_id:
            query = query.where(Session.user_id == user_id)
            count_query = count_query.where(Session.user_id == user_id)

        total_result = await db.execute(count_query)
        total = total_result.scalar()

        result = await db.execute(
            query.order_by(Session.updated_at.desc())
            .offset(offset)
            .limit(page_size)
        )
        sessions = result.scalars().all()

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": [
                {
                    "session_id": s.session_id,
                    "title": s.title,
                    "message_count": s.message_count,
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                    "updated_at": s.updated_at.isoformat() if s.updated_at else None,
                }
                for s in sessions
            ],
        }

    @staticmethod
    async def delete_session(db: AsyncSession, session_id: str) -> bool:
        """删除会话"""
        result = await db.execute(
            select(Session).where(Session.session_id == session_id)
        )
        session = result.scalar_one_or_none()
        if not session:
            return False
        await db.delete(session)
        await db.commit()
        return True
