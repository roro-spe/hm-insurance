# 安心保保险商城与智能顾问

安心保是一个用于本地演示的保险商城与 AI 顾问项目。项目串联产品浏览、保险条款问答、RAG 检索、保险方案确认保存和投保状态演示。数据库初始化脚本提供 12 条演示产品记录，仓库包含 10 份匹配的条款 PDF 和 10 份费率表 PDF。

## 项目目标与演示范围

项目用于演示以下业务流程：

1. 浏览保险产品，按险种筛选和分页查看。
2. 与智能顾问进行流式对话，创建和管理多个咨询会话。
3. 根据具体产品查询保险条款，回答时显示引用来源和章节位置。
4. 根据用户需求生成保险方案，在用户确认后保存方案。
5. 从方案项进入投保页面，展示多步骤投保演示页面。

理赔和转人工分支目前返回占位回复。投保页面不接入保险公司核保或支付渠道。前端方案查询和投保状态更新请求目前没有对应的 FastAPI 路由，因此后端状态更新尚未接通。登录使用前端固定演示身份，后端接口通过 `X-User-Id` 接收用户编号，不构成正式身份认证或授权。项目不用于真实保险销售、支付或客户数据处理。

## 需求概览

| 演示需求       | 对应实现                                    |
| ---------- | --------------------------------------- |
| 查看产品和险种    | 产品 API、分类筛选、分页产品卡片                      |
| 持续多轮咨询     | 聊天会话表、LangGraph PostgreSQL Checkpointer |
| 保险条款回答可追溯  | 按产品检索条款，输出引用编号和章节来源                     |
| 推荐方案需要用户把关 | Agent 生成方案后触发 Graph interrupt，用户确认后再保存  |
| 展示投保流程     | 多步骤前端演示页面；方案读取和状态更新 API 尚未接入 FastAPI    |
| 能处理理赔和人工请求 | 当前仅有路由分支和占位回复，未接入理赔系统或客服平台              |

## 技术选型

| 层次        | 技术                                       | 在项目中的用途                          |
| --------- | ---------------------------------------- | -------------------------------- |
| Web 前端    | React、TypeScript、Vite、Ant Design         | 产品列表、咨询界面、条款引用展示和投保演示页面          |
| API 服务    | Python、FastAPI、Pydantic、SQLAlchemy Async | REST API、数据校验、异步业务访问和 SSE 对话流    |
| Agent 编排  | LangChain、LangGraph                      | 意图路由、保险顾问工具调用、会话状态和人工确认中断        |
| 对话与整理模型   | DeepSeek，经 LangChain Chat Model 接入       | 意图分类、保险顾问回答、条款 Markdown 结构整理     |
| 文档解析      | MinerU                                   | 将保险条款 PDF 解析为 Markdown           |
| Embedding | DashScope `text-embedding-v4`，也可配置 Ollama | 生成查询和条款文本的向量                     |
| 向量检索      | Milvus 3，LangChain Milvus 集成             | 保存子块，执行稠密向量与 BM25 稀疏检索           |
| 重排        | DashScope `qwen3.7-text-rerank`，Milvus 服务端调用 | 对候选检索结果做语义重排；不可用时回退到 Milvus RRF  |
| 关系型存储     | PostgreSQL 16                            | 产品、方案、聊天会话、LangGraph 检查点和 RAG 父块 |
| 本地基础设施    | Docker Compose、etcd、MinIO                | 启动 PostgreSQL 和 Milvus 所需服务      |

### 选型说明

- FastAPI 的异步接口与流式响应适合聊天和数据库访问。
- LangGraph 将意图识别、子 Agent、会话状态和用户确认步骤组织为可恢复的工作流。PostgreSQL Checkpointer 用于跨请求保存对话状态。
- RAG 使用父子块。较短的子块用于精确召回，较完整的父块作为模型上下文，减少条款被切碎后丢失上下文的问题。
- PostgreSQL 保存结构化业务数据和父块内容，Milvus 保存检索用子块向量，按数据形态分工。
- 检索先在产品范围内召回候选，再做重排，并将条款引用元数据单独发给前端。

## 系统结构

```mermaid
flowchart LR
    U[浏览器 React 前端] -->|REST / SSE| API[FastAPI]
    API --> G[LangGraph 主流程]
    G --> R[意图识别]
    R --> A[保险顾问 Agent]
    A -->|产品查询 / 方案保存| PG[(PostgreSQL)]
    A -->|产品条款检索| M[Milvus 混合检索与重排]
    M --> PG
    API -->|会话与检查点| PG
    I[条款 PDF] --> P[MinerU 解析与 Markdown 整理]
    P --> C[父子块切分]
    C -->|子块与向量| M
    C -->|父块与章节路径| PG
```

## RAG 知识库设计

### 文档来源

演示资料随仓库提供：

- `08.保险条款/data/raw/kb` 中的 10 份产品条款 PDF，用于 RAG 导入。
- `08.保险条款/data/raw/rate_tables` 中的 10 份费率表 PDF，用于演示资料查阅。

条款文件名需要与 PostgreSQL `products.clause_name` 字段一致。`scripts/ingest_rag.py` 从产品表读取产品，再按条款文件名匹配 PDF。

### 离线导入流程

运行 `uv run python scripts/ingest_rag.py` 后，系统按产品执行以下步骤：

1. MinerU 从条款 PDF 提取 Markdown。
2. DeepSeek 只整理 Markdown 标题和结构，提示词要求保留原文内容。
3. 先按 Markdown 一级和二级标题切分父块。超长章节再参考三级标题拆分，默认父块上限为 2000 字符。
4. 父块继续切分为约 500 字符的子块，重叠 50 字符，并添加章节路径作为检索上下文。
5. 子块经 Embedding 模型向量化后写入 Milvus，同时使用中文 BM25 稀疏检索。
6. 父块正文、产品编号、条款名和章节路径写入 PostgreSQL `parent_chunks` 表。

### 在线检索与引用

用户询问具体产品条款时，顾问先按名称解析产品编号，再在该产品范围内做混合检索。Milvus 检索器最多获取 10 个候选，并按工具传入的数量参数选择结果。系统优先使用配置的语义重排模型排序，返回子块对应的父块。若 Milvus 明确报告外部重排模型权限或访问错误，当前进程会切换为 Milvus 内置 RRF 重排。

回答正文使用 `[ref-001]` 形式的引用标记。后端通过 SSE 的 `additional_info` 事件发送来源信息，前端据此展示产品、条款章节和引用内容。

## 主要模块

```text
agent-service/
├── app/agents/          主 Graph、意图路由、顾问 Agent 和工具
├── app/modules/         产品、聊天、会话、知识库和方案业务模块
├── app/rag/             PDF 入库流程、父子块、检索器和数据访问
├── app/infra/           PostgreSQL、Milvus 和 LangGraph Checkpointer
├── scripts/             知识库导入脚本
└── data/raw/kb/         旧版本地资料目录，当前导入使用仓库根目录资料
frontend/src/            产品商城、顾问聊天和投保演示页面
deploy/                  Docker Compose、数据库初始化 SQL 和 Milvus 示例配置
08.保险条款/              随仓库发布的条款与费率 PDF
```

## 主要 API

后端默认监听 `http://127.0.0.1:8001`。完整 schema 可在服务启动后查看 `/docs`。

| 方法       | 路径                                       | 用途               |
| -------- | ---------------------------------------- | ---------------- |
| `GET`    | `/api/v1/products`                       | 按险种分页查询产品        |
| `GET`    | `/api/v1/products/candidates`            | 按险种和保费条件查询推荐候选产品 |
| `POST`   | `/api/v1/chat-threads`                   | 创建聊天会话           |
| `GET`    | `/api/v1/chat-threads`                   | 查询用户会话列表         |
| `GET`    | `/api/v1/chat-threads/{thread_id}/messages` | 查询会话消息历史         |
| `PATCH`  | `/api/v1/chat-threads/{thread_id}`       | 修改会话标题           |
| `DELETE` | `/api/v1/chat-threads/{thread_id}`       | 删除会话             |
| `POST`   | `/api/v1/chat`                           | 发送消息并接收 SSE 流    |

聊天和会话接口通过 `X-User-Id` 请求头标记演示用户。聊天 SSE 事件包括消息增量、`additional_info` 引用信息、`interrupt` 用户确认请求和 `done` 结束标记。

保险方案保存由顾问 Agent 的工具直接写入 PostgreSQL。前端还会请求 `GET /api/v1/insurance-plans/{plan_id}` 和 `PATCH /api/v1/insurance-plans/{plan_id}/items/{item_id}/insured`，但这两个路由尚未在 `app/main.py` 注册。

## 环境要求

- Python 3.14 或更高版本。依赖使用 uv 和 `agent-service/uv.lock` 锁定。
- Node.js 和 npm，用于安装前端依赖和启动 Vite。
- Docker Desktop 或 Docker Engine，需支持 Docker Compose。
- DeepSeek API Key，用于对话、意图识别和条款 Markdown 整理。
- DashScope API Key，用于默认 Embedding。若选择 Ollama，可改用本地 Embedding 服务。
- MinerU Token，用于 PDF 解析。
- 可选的 Milvus 服务端 DashScope API Key，用于外部语义重排。未配置或服务不可用时，检索器会对指定权限错误回退到 RRF。

模型和文档解析服务通过外部 API 调用。RAG 初次导入会处理多份条款，可能产生模型调用费用和较长等待时间。

### 主要配置

后端配置放在 `agent-service/.env`，Compose 配置放在仓库根目录 `.env`。两个文件职责不同。

| 配置                                       | 用途                                       |
| ---------------------------------------- | ---------------------------------------- |
| `DEEPSEEK_API_KEY`、`CHAT_MODEL`          | Agent 对话、意图分类和条款 Markdown 整理             |
| `MINERU_TOKEN`                           | 调用 MinerU 解析条款 PDF                       |
| `DASHSCOPE_API_KEY`                      | DashScope Embedding；Milvus 服务端重排凭证另配在 `deploy/milvus/user.yaml` |
| `EMBEDDING_PROVIDER`、`EMBEDDING_MODEL`   | 选择 `dashscope` 或 `ollama` 及对应的向量模型       |
| `RAG_DATA_DIR`                           | 条款 PDF 根目录，模板指向仓库的 `08.保险条款/data/raw/kb` |
| `MILVUS_URI`、`MILVUS_COLLECTION`         | Milvus 连接地址和集合名称                         |
| `RAG_RERANK_MODEL`                       | Milvus 服务端使用的重排模型名称                      |
| `DB_HOST`、`DB_PORT`、`DB_NAME`、`DB_USER`、`DB_PASSWORD` | 后端 PostgreSQL 连接信息                       |
| `POSTGRES_*`、`MINIO_*`、`MILVUS_PORT`     | Docker Compose 服务初始化与端口映射                |

已建向量库依赖原有 Embedding 模型和 Milvus 集合配置。更换 Embedding 模型时需要重新导入知识库。

## 本地启动

### 1. 配置环境变量

在仓库根目录建立 Compose 配置，并设置本机 PostgreSQL 和 MinIO 密码：

```powershell
Copy-Item .env.example .env
```

创建后端配置并填入 DeepSeek、DashScope 和 MinerU 凭证：

```powershell
Copy-Item agent-service/.env.example agent-service/.env
```

Milvus 服务端语义重排配置可选。需要使用 DashScope 重排时复制模板并设置 API Key：

```powershell
Copy-Item deploy/milvus/user.yaml.example deploy/milvus/user.yaml
```

本机 `.env`、`agent-service/.env` 和 `deploy/milvus/user.yaml` 已加入忽略规则，不要将真实凭证提交到 GitHub。

### 2. 启动 PostgreSQL 和 Milvus

```powershell
docker compose --env-file .env -f deploy/docker-compose.yml up -d
```

Compose 会启动 PostgreSQL、etcd、MinIO、Milvus 和 Attu。首次创建 PostgreSQL 数据卷时，`deploy/postgres/init` 下的 SQL 会初始化业务表、Agent 会话表和演示产品数据。

### 3. 安装并启动后端

```powershell
Set-Location agent-service
uv sync
uv run python -m app.main
```

FastAPI 地址为 `http://127.0.0.1:8001`，接口文档为 `http://127.0.0.1:8001/docs`。

### 4. 安装并启动前端

另开终端：

```powershell
Set-Location frontend
npm ci
npm run dev
```

Vite 默认运行在 `http://localhost:5173`，并将 `/api` 代理到 `http://127.0.0.1:8001`。若后端地址不同，可复制 `frontend/.env.example` 为 `frontend/.env.local` 后修改 `VITE_BACKEND_HOST` 和 `VITE_BACKEND_PORT`。

## 构建 RAG 索引

确保 Docker 服务和后端环境变量已配置，再执行：

```powershell
Set-Location agent-service
uv run python scripts/ingest_rag.py
```

脚本从 PostgreSQL 产品表读取产品信息，并从 `08.保险条款/data/raw/kb` 匹配条款文件。可指定单个产品或限制处理数量：

```powershell
uv run python scripts/ingest_rag.py --product-id 1
uv run python scripts/ingest_rag.py --limit 3
```

索引会写入 PostgreSQL 和 Milvus。数据库中的产品数据、条款文件名、Embedding 模型和 Milvus 集合配置需要相互匹配。切换已建库的 Embedding 模型后，应重新构建对应向量数据。

## 常用前端命令

```powershell
Set-Location frontend
npm run lint
npm run build
```

仓库目前没有覆盖主要业务流程的自动化测试套件。
