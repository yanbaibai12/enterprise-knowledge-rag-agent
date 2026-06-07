# 企业知识库 RAG-Agent 系统

基于 **FastAPI + LangChain/LangGraph + Qdrant** 构建的企业级知识库智能问答系统，支持文档管理、混合检索、RAG 增强问答、Agent 自主推理，并提供流式 SSE 响应。

---

## 功能特性

| 模块 | 功能 |
|------|------|
| **认证** | JWT 双 Token（access + refresh）、bcrypt 密码哈希、RBAC 角色权限（ADMIN/USER） |
| **文档管理** | 支持 PDF/DOCX/PPTX/TXT/MD 多格式上传、异步解析、智能切片、向量化入库 |
| **混合检索** | BGE-M3 向量语义 + Qdrant MatchText 关键词全文，两阶段召回 + 加权线性融合 |
| **RAG 问答** | 基于检索增强生成、支持流式 SSE 输出、自动引用来源、Token/成本统计 |
| **Agent** | LangGraph ReAct Agent、4 内置工具（搜索/摘要/统计/对比）、自动降级 RAG |
| **安全** | 审计日志、数据隔离（user_id 过滤）、CSRF 防护 |
| **可观测** | 请求耗时日志、Prometheus 指标、trace_id 全链路追踪 |
| **部署** | Docker Compose 一键编排、Nginx 反向代理（SSE 无缓冲透传） |

---

## 技术栈

```
Web 框架     FastAPI + Uvicorn
数据库       SQLAlchemy (async) + MySQL/SQLite
向量数据库   Qdrant (本地文件 / 网络双模式)
LLM         LangChain ChatOpenAI (Ollama / OpenAI / DeepSeek)
Agent       LangGraph create_react_agent
Embedding   Ollama BGE-M3 (1024维)
缓存        Redis (可选)
监控        Prometheus + 结构化日志
部署        Docker + Nginx
```

---

## 快速开始

### 环境要求

- Python 3.10+
- Ollama（本地 LLM，可选）
- Redis（可选，Agent 会话持久化需要）
- Docker & Docker Compose（生产部署）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，至少修改 JWT_SECRET
```

关键配置项：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `LLM_PROVIDER` | LLM 提供商 (ollama/openai/deepseek) | `ollama` |
| `LLM_MODEL` | 模型名称 | `qwen2.5:7b` |
| `LLM_BASE_URL` | API 地址 | `http://localhost:11434/v1` |
| `EMBEDDING_MODEL` | 向量模型 | `bge-m3` |
| `JWT_SECRET` | JWT 签名密钥 | 随机生成 |
| `RATE_LIMIT_ENABLED` | 速率限制开关 | `true` |

### 3. 启动 Ollama（可选，使用本地模型时需要）

```bash
ollama serve
ollama pull qwen2.5:1.5b
ollama pull bge-m3
```

### 4. 启动应用

```bash
# 开发模式
python main.py

# 或使用 uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

访问 `http://localhost:8000`

### 5. Docker Compose 部署（推荐）

```bash
docker-compose up -d
```

这将启动：
- Nginx（反向代理，端口 80）
- FastAPI 应用（端口 8000）
- Redis（端口 6379）

---

## API 概览

### 认证

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/auth/register` | 用户注册 |
| POST | `/auth/login` | 用户登录 |
| POST | `/auth/refresh` | 刷新 Token |
| GET | `/auth/me` | 获取当前用户信息 |

### 文档管理

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/documents/upload` | 上传文档 |
| POST | `/documents/upload/batch` | 批量上传 |
| GET | `/documents/list` | 文档列表 |
| GET | `/documents/{id}` | 文档详情 |
| DELETE | `/documents/{id}` | 删除文档 |
| GET | `/documents/stats/overview` | 知识库统计 |

### 对话

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/chat/rag` | RAG 问答（支持流式） |
| POST | `/chat/agent` | Agent 智能问答 |
| GET | `/chat/search` | 纯检索 |
| GET | `/chat/sessions` | 会话列表 |
| GET | `/chat/sessions/{id}/history` | 对话历史 |
| DELETE | `/chat/sessions/{id}` | 删除会话 |

### 系统

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/metrics` | Prometheus 指标 |
| POST | `/admin/reload-config` | 配置热更新（管理员） |

---

## 项目结构

```
rag_agent_python/
├── main.py                 # 应用入口
├── api/                    # 路由层
│   ├── auth.py             # 认证接口
│   ├── chat.py             # 对话接口
│   ├── document.py         # 文档接口
│   └── deps.py             # 依赖注入
├── services/               # 业务逻辑层
│   ├── auth_service.py     # 认证服务
│   ├── chat_service.py     # 对话服务
│   └── document_service.py # 文档服务
├── core/                   # 核心引擎
│   ├── rag_engine.py       # RAG 引擎
│   ├── agent_engine.py     # Agent 引擎
│   ├── vector_store.py     # 向量存储
│   ├── llm_factory.py      # LLM 工厂
│   └── document_parser.py  # 文档解析
├── models/                 # 数据模型
│   ├── database.py         # ORM 模型
│   └── schemas.py          # Pydantic Schema
├── middleware/              # 中间件
│   ├── error_handler.py    # 全局异常处理
│   └── audit.py            # 审计日志
├── config/                 # 配置
│   └── settings.py         # 配置管理
├── utils/                  # 工具函数
│   └── jwt_utils.py        # JWT 工具
├── tests/                  # 测试
│   ├── test_auth.py
│   ├── test_chat.py
│   ├── test_documents.py
│   └── ...
├── static/                 # 前端页面
├── nginx/                  # Nginx 配置
│   └── nginx.conf
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## License

MIT
