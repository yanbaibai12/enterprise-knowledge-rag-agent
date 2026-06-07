"""
SQLAlchemy ORM Models — 数据库表映射
"""
from sqlalchemy import (
    Column, Integer, String, Text, DateTime, BigInteger,
    Float, Enum, ForeignKey, JSON, Boolean
)
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.sql import func
import enum

Base = declarative_base()

# SQLite 兼容：BIGINT 在 SQLite 中不会触发 autoincrement，
# 需要 INTEGER PRIMARY KEY。MySQL 不受影响。
_PKType = BigInteger().with_variant(Integer(), "sqlite")


# ==================== 枚举类型 ====================

class UserRole(str, enum.Enum):
    ADMIN = "ADMIN"
    USER = "USER"


class DocumentStatus(str, enum.Enum):
    UPLOADED = "UPLOADED"
    PARSING = "PARSING"
    VECTORIZING = "VECTORIZING"
    READY = "READY"
    FAILED = "FAILED"


# ==================== 用户表 ====================

class User(Base):
    __tablename__ = "users"

    id = Column(_PKType, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    real_name = Column(String(50), nullable=True)
    email = Column(String(100), nullable=True)
    role = Column(String(20), default=UserRole.USER.value)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    sessions = relationship("Session", back_populates="user")


# ==================== 文档表 ====================

class Document(Base):
    __tablename__ = "documents"

    id = Column(_PKType, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(20), nullable=False)
    file_size = Column(BigInteger, default=0)
    file_path = Column(String(500), nullable=False)
    status = Column(String(20), default=DocumentStatus.UPLOADED.value, index=True)
    chunk_count = Column(Integer, default=0)
    description = Column(Text, nullable=True)
    metadata_json = Column(JSON, nullable=True, comment="额外元数据")
    creator_id = Column(_PKType, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


# ==================== 文档分块表 ====================

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(_PKType, primary_key=True, autoincrement=True)
    document_id = Column(_PKType, ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    char_count = Column(Integer, default=0)
    metadata_json = Column(JSON, nullable=True)
    vector_id = Column(String(255), nullable=True, comment="Qdrant 中的向量 ID")
    created_at = Column(DateTime, server_default=func.now())

    document = relationship("Document", back_populates="chunks")


# ==================== 会话表 ====================

class Session(Base):
    __tablename__ = "sessions"

    id = Column(_PKType, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    user_id = Column(_PKType, ForeignKey("users.id"), nullable=True)
    title = Column(String(200), default="新对话")
    message_count = Column(Integer, default=0)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    user = relationship("User", back_populates="sessions")
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")


# ==================== 消息表 ====================

class Message(Base):
    __tablename__ = "messages"

    id = Column(_PKType, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id", ondelete="CASCADE"), index=True)
    role = Column(String(20), nullable=False)    # user / assistant / system / tool
    content = Column(Text, nullable=True)
    tool_calls_json = Column(JSON, nullable=True)  # tool_calls 记录
    tokens_used = Column(Integer, default=0)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cost = Column(Float, default=0.0)
    llm_model = Column(String(100), nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    session = relationship("Session", back_populates="messages")
