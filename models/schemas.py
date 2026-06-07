"""
Pydantic Models — API 请求/响应 Schema
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Any
from datetime import datetime
from enum import Enum


# ==================== 通用 ====================

class PageRequest(BaseModel):
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)


class PageResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[Any]


class Result(BaseModel):
    """统一响应格式"""
    code: int = 200
    message: str = "success"
    data: Any = None
    timestamp: datetime = Field(default_factory=datetime.now)

    @staticmethod
    def success(data: Any = None, message: str = "success") -> dict:
        return {"code": 200, "message": message, "data": data, "timestamp": datetime.now().isoformat()}

    @staticmethod
    def error(message: str = "error", code: int = 500) -> dict:
        return {"code": code, "message": message, "data": None, "timestamp": datetime.now().isoformat()}


# ==================== 认证 ====================

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=50)
    password: str = Field(..., min_length=6)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=50)
    password: str = Field(..., min_length=6, max_length=100)
    email: Optional[str] = None
    real_name: Optional[str] = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"
    expires_in: int


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1)


class UserInfo(BaseModel):
    id: int
    username: str
    real_name: Optional[str]
    email: Optional[str]
    role: str
    created_at: datetime


# ==================== 文档管理 ====================

class DocumentStatus(str, Enum):
    UPLOADED = "UPLOADED"
    PARSING = "PARSING"
    VECTORIZING = "VECTORIZING"
    READY = "READY"
    FAILED = "FAILED"


class DocumentInfo(BaseModel):
    id: int
    filename: str
    file_type: str
    file_size: int
    status: DocumentStatus
    chunk_count: int = 0
    description: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[DocumentInfo]


class DocumentUpdateRequest(BaseModel):
    description: Optional[str] = None


# ==================== 对话 ====================

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str


class ChatRequest(BaseModel):
    session_id: Optional[str] = None   # None = 新建会话
    message: str = Field(..., min_length=1)
    stream: bool = False


class SourceInfo(BaseModel):
    """RAG 引用来源"""
    document_name: str
    chunk_index: int
    content_snippet: str    # 相关片段摘要
    similarity_score: float


class TokenUsage(BaseModel):
    """Token 用量与成本"""
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    model: str = ""


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[SourceInfo] = []
    tokens_used: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    model: str = ""


class SessionInfo(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


# ==================== Agent ====================

class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    stream: bool = False


class ToolCallInfo(BaseModel):
    """Agent 工具调用记录"""
    tool_name: str
    arguments: dict
    result: Any = None
    success: bool


class AgentResponse(BaseModel):
    session_id: str
    answer: str
    reasoning: str = ""                 # Agent 思考过程
    tool_calls: List[ToolCallInfo] = [] # 工具调用链
    tokens_used: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    model: str = ""


# ==================== 知识库统计 ====================

class KnowledgeStats(BaseModel):
    document_count: int
    chunk_count: int
    total_size_mb: float
    status_distribution: dict


class SearchResult(BaseModel):
    document_name: str
    content: str
    score: float
    metadata: dict = {}
