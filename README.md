# Personal Research Agent（个人长期记忆 AI Agent）

面向个人使用的 AI Agent 后端：DeepSeek / OpenAI 兼容 API 负责推理，LangGraph 编排工作流，
PostgreSQL 保存规范数据，Qdrant 提供可重建的长期记忆向量索引，SearXNG + Trafilatura 负责联网检索。

> 本版本在原有 starter 基础上升级，重点实现 **长期记忆系统（P1）** 和 **上下文压缩系统（P2）**，
> 并完成 **P0 可运行性**、**P3 联网搜索** 与 **官方 chat-demo / 多协议 / 多模态接入**。
> 原始数据库结构、公开类名和 API 路径均保持兼容，所有结构变更通过编号迁移脚本完成。
>
> 2026-11 补充：已接入 DeepSeek 官方 Messages / Responses / Chat Completions 协议、原生
> Thinking、联网搜索、深度思考搜索、URL 阅读、Files、ASR、TTS、OCR；浏览器端使用
> [`frontend/`](frontend/)（基于官方 chat-demo）并只持有 **应用访问令牌**，不持有 DeepSeek Key。
> Embedding / Reranker 改为云端调用（默认 SiliconFlow `BAAI/bge-m3` 与
> `BAAI/bge-reranker-v2-m3`），启动时不再下载模型。

---

## 0. 2026-11 补充开发验收

| 能力 | 状态 | 验证 |
|---|---|---|
| 官方 chat-demo 改造为调用本项目 FastAPI | ✅ | `frontend/` 可 `pnpm type` / `pnpm build`；`/anthropic/v1/messages`、`/ui/sessions` 集成测试 |
| Messages API + SSE + thinking/signature | ✅ 真实 API | 真实 DeepSeek `deepseek-flash` 流式返回 thinking、signature、text、message_stop |
| 原生联网搜索 / 深度思考搜索 / URL 阅读 | ✅ 真实 API | 真实 API 返回 `server_tool_use`、`web_search_tool_result`、`web_fetch_tool_result`、citations |
| Files / ASR / TTS / OCR | ✅ 全部实测 | 真实上传/删除文本文件、真实 TTS→WAV→ASR 往返、真实 PNG OCR（返回 `HELLO DEEPMIRROR 2026`） |
| 浏览器不暴露 DeepSeek Key | ✅ | 浏览器只发送 `X-API-Key: API_ACCESS_TOKEN`；上游 Key 仅存在服务端环境变量 |
| PostgreSQL 为历史权威源 | ✅ | `PUT/GET /ui/sessions` + `messages` 镜像；IndexedDB 仅缓存/离线回退 |
| 云端 Embedding / BGE Reranker | ✅ 真实 API | `BAAI/bge-m3` 返回 1024 维；`bge-reranker-v2-m3` 返回相关性分数 |
| 原生 / 自研搜索模式切换 | ✅ | `X-Search-Mode: native|custom`；custom 会移除原生工具，避免同轮双搜索 |
| 原生工具历史 reasoning 保留 | ✅ 代码路径 | `thinking` 块与 `signature` 原样回传；Messages 代理不重组内容块 |
| 真实 Qdrant 服务端 / 真实 SearXNG / Docker Compose | ⚠️ 未验证 | 当前环境无 Docker / 外部 SearXNG；使用 Qdrant 进程内模式与 FakeWebSearch 测试 |

测试结果（2026-11-22）：

```text
72 passed
```

---

## 1. 当前完成度（诚实标注）

| 阶段 | 内容 | 状态 | 验证方式 |
|---|---|---|---|
| P0 | 依赖修正、配置化、数据库迁移机制、Docker Compose、健康检查 | ✅ 已完成 | `compileall`、YAML 解析、真实 PostgreSQL 16 迁移 |
| P0 | PostgreSQL 持久化 / LangGraph Checkpoint 保存与恢复 | ✅ 已完成 | 真实 PostgreSQL 集成测试（`tests/test_graph.py`） |
| P0 | LLM API 调用 | ✅ 真实深入验证 | DeepSeek 官方 `deepseek-flash`：普通、流式、Thinking、原生搜索、Files、ASR、TTS 均实测；SiliconFlow 作为回退 |
| P0 | Qdrant 连接 | ⚠️ 部分验证 | 使用 Qdrant 官方 `AsyncQdrantClient(location=":memory:")` 进程内模式完成全部记忆测试；**未连接真实 Qdrant 服务端** |
| P1 | 记忆抽取、分类、去重、冲突、检索、CRUD、索引重建、过期 | ✅ 已完成 | 真实 PostgreSQL + Qdrant local + Fake LLM（13 项测试），另有真实 LLM 抽取冒烟 |
| P2 | Token Budget、Sliding Window、L1/L2 结构化摘要、自动压缩、指标、摘要重校正 | ✅ 已完成 | 真实 PostgreSQL + Fake LLM（14 项上下文测试 + 5 项 Graph 测试），含 120 轮长对话压缩测试 |
| P3 | SearXNG、Query 规划、并行搜索、去重、抓取、引用、缓存、SSRF | ✅ 代码与测试完成 | `httpx.MockTransport` 模拟 SearXNG/网页（8 项测试）；**未连接真实 SearXNG/公网实测** |
| P4 | 官方 chat-demo、Messages/Responses/Chat、原生 Thinking/Search/Files/ASR/TTS/OCR | ✅ 代码与真实 API 冒烟 | 72 项自动化测试 + 真实 DeepSeek API 冒烟 |
| — | Docker Compose 实际启动 | ❌ 未验证 | 当前开发环境没有 Docker Engine |

**不要**把“单元/集成测试通过”理解为“已在生产 Docker 环境端到端运行”。上线前请按第 12 节逐项验证。

测试结果（本次开发环境）：

```text
72 passed
```

---

## 2. 技术栈与数据归属

| 模块 | 技术 | 职责 |
|---|---|---|
| LLM | DeepSeek API / SiliconFlow 测试平台 | 规划、回答、摘要、记忆抽取与冲突判定 |
| Agent 编排 | LangGraph + PostgreSQL Checkpointer | 节点、条件路由、跨请求状态恢复 |
| API | FastAPI | 对话、记忆、会话、项目、用量、健康检查 |
| 规范数据 | PostgreSQL | 消息原文、摘要版本、项目、事件、记忆、搜索来源、Token 用量、审计 |
| 向量索引 | Qdrant | 记忆向量与过滤，完全可从 PostgreSQL 重建 |
| Embedding | 云端 OpenAI 兼容 API（默认 SiliconFlow `BAAI/bge-m3`，1024 维） | 记忆向量；启动时不下载模型 |
| Reranker | 云端 BGE Reranker（默认 `BAAI/bge-reranker-v2-m3`） | 记忆混合检索后的重排 |
| 搜索 | SearXNG | 聚合搜索（JSON API） |
| 正文提取 | trafilatura | 网页正文与去噪 |
| 反向代理 | Caddy | HTTPS/TLS |
| Redis | Redis | 为后续异步任务预留，当前未作为强依赖 |

**PostgreSQL 是唯一规范数据源；Qdrant 只是索引。** 删除/更新/过期记忆时都会同步删除或更新向量。

---

## 3. 目录结构

```text
DeepMirror/
├── app/
│   ├── main.py              # FastAPI 生命周期、鉴权、限流、全部 HTTP API
│   ├── config.py            # 全部环境变量与预算推导（无硬编码上下文窗口）
│   ├── database.py          # 迁移运行器（schema_migrations + 校验和）
│   ├── repositories.py      # 数据库访问层（会话/消息/摘要/项目/来源/用量）
│   ├── graph.py             # LangGraph 工作流与节点
│   ├── context_manager.py   # Token 预算、滑动窗口、L1/L2 压缩、Prompt 组装
│   ├── summarizer.py        # 结构化摘要 Schema、合并、L1/L2 提示词
│   ├── tokenizer.py         # Token 估算（tiktoken × 保守系数）
│   ├── memory.py            # 记忆抽取/分类/去重/冲突/检索/管理/版本/时间线
│   ├── embeddings.py        # 云端 Embedding + BGE Reranker（可注入 Fake）
│   ├── model_profile.py     # 从 /models 读取真实上下文窗口
│   ├── official_chat.py     # 官方 chat-demo 兼容 API + UI 会话同步
│   ├── security.py           # 应用访问令牌鉴权（浏览器不持有上游 Key）
│   ├── search.py            # SearXNG + trafilatura + SSRF 防护 + 缓存
│   ├── llm.py               # Messages / Responses / Chat / Files / ASR / TTS / OCR
│   ├── telemetry.py         # Token/延迟/成本/估算偏差记录
│   └── utils.py             # JSON 解析、哈希、关键词等工具
├── sql/
│   ├── 001_init.sql         # 原始基线 Schema（保留不动）
│   ├── 002_memory_enhancements.sql
│   ├── 003_context_compression.sql
│   └── 004_official_chat.sql # 记忆来源/版本/质量、流式恢复、压缩运行、UI 会话
├── frontend/                # 基于官方 chat-demo 的前端（pnpm + rspack）
├── scripts/
│   ├── reindex_memories.py  # 从 PostgreSQL 重建 Qdrant
│   ├── expire_memories.py   # 归档过期记忆
│   ├── recalibrate_summaries.py # 基于原始消息重校正摘要
│   ├── backup_postgres.sh
│   └── restore_postgres.sh
├── tests/                   # 72 项单元/集成测试 + Fake LLM/Embedder/WebSearch
├── docs/                    # 架构、API、开发记录
├── docker-compose.yml
├── Dockerfile
├── requirements.txt / requirements-dev.txt
└── .env.example
```

---

## 4. 部署与启动

### 4.1 前置条件

- Linux 服务器（建议 4 vCPU / 8 GB RAM 起；Embedding/Reranker 走云端，不再需要本地模型内存）。
- Docker Engine + Docker Compose Plugin（前端在镜像构建阶段由 Node 22 构建）。
- 域名（生产环境）或 `localhost`（本地）。
- DeepSeek 官方 API Key；Embedding/Reranker 使用 SiliconFlow Key（可复用 `TEST_API_KEY`）。

### 4.2 配置环境变量

```bash
cp .env.example .env
openssl rand -hex 32   # 可分别用于数据库密码、SearXNG secret、API token
```

至少修改：

- `DEEPSEEK_API_KEY`（生产）或保留占位并填写 `TEST_API_KEY`（测试平台自动生效）
- `POSTGRES_PASSWORD` 与 `DATABASE_URL`（两者密码必须一致）
- `SEARXNG_SECRET`
- `API_ACCESS_TOKEN`（浏览器登录用；不是 DeepSeek Key）
- `DOMAIN`
- `MODEL_CONTEXT_TOKENS`（可保留初值；`MODEL_CONTEXT_AUTO=true` 会从 `/models` 读取真实窗口）
- `EMBEDDING_MODEL=BAAI/bge-m3`、`EMBEDDING_DIMENSIONS=1024`
- `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`

> 配置优先级：`DEEPSEEK_API_KEY` 有效时用 DeepSeek；为空或仍是 `replace-*` 占位时自动使用
> `TEST_API_KEY` + `TEST_BASE_URL`。日志只打印 provider 名称，不打印 Key。
> Embedding/Reranker 默认复用 `TEST_API_KEY` 与 SiliconFlow 端点，**不会在启动时下载模型**。

### 4.3 启动

```bash
docker compose config          # 检查展开后的配置
docker compose up -d --build
docker compose ps
docker compose logs -f api
curl -sS http://localhost/health
```

镜像构建会先用 Node 22 + pnpm 构建 `frontend/dist`，再复制进运行镜像；API 与前端同源，
浏览器只访问本服务的 `/anthropic/v1/*`、`/v1/tools/*`、`/ui/*`。

### 4.4 本地（非 Docker）运行

```bash
conda create -n agent python=3.12 -y
conda activate agent
pip install -r requirements-dev.txt
cp .env.example .env             # 修改 DATABASE_URL、DEEPSEEK_API_KEY、TEST_API_KEY 等
# PostgreSQL 必需；Qdrant 可用本地服务或 QDRANT_LOCAL_PATH=":memory:"（仅调试）
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

前端开发（另一个终端）：

```bash
cd frontend
corepack enable && corepack prepare pnpm@9.15.0 --activate
pnpm install --frozen-lockfile
pnpm dev        # http://localhost:8090，API 代理到 http://127.0.0.1:8001
pnpm build      # 产物 frontend/dist，FastAPI 会自动挂载
```

---

## 5. 数据库 Schema 与迁移机制

### 5.1 基线 Schema（保持兼容）

`sql/001_init.sql` **未修改**，原有表、字段、索引和约束全部保留：

`conversations`、`messages`、`conversation_summaries`、`projects`、`project_events`、
`memory_items`、`search_sources`、`model_usage`。

### 5.2 迁移运行器

`app/database.py` 在应用启动时自动：

1. 创建 `schema_migrations(version, name, checksum, applied_at)`；
2. 按文件名序号扫描 `sql/NNN_*.sql`；
3. 每个迁移在独立事务中执行；
4. 记录 SHA-256 校验和——**已应用的迁移文件被修改会直接报错**；
5. 使用 PostgreSQL advisory lock 防止多实例并发迁移。

已有数据库升级时，应用启动会自动补齐 002/003/004，**不会删除或重建用户数据**。

新增迁移示例：

```sql
-- sql/005_add_something.sql
ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS example TEXT;
```

所有迁移必须幂等（`IF NOT EXISTS` / `COALESCE`），因为基线迁移也会在旧库上重放一次。

### 5.3 002 / 003 / 004 新增内容

| 迁移 | 内容 |
|---|---|
| `002_memory_enhancements.sql` | `memory_items.superseded_by / source_conversation_id / access_count / last_accessed_at / embedding_model / keywords / is_pinned`；`memory_events` 审计表；`pg_trgm` 模糊检索索引；项目/状态/更新时间索引 |
| `003_context_compression.sql` | `conversation_summaries.structured / source_message_ids / model / input_tokens / output_tokens / compression_run_id`；`conversations.project_id / metadata`；`model_usage.cached_input_tokens / provider` |
| `004_official_chat.sql` | 记忆 `source_quotes / source_roles / event_time / version / project_phase / quality_score / quality_notes`；`memory_item_versions`；`compression_runs`；`messages.client_id / status`；`stream_runs / stream_events`；`uploaded_files`；`model_usage.estimation_ratio / protocol / reasoning_tokens` |

LangGraph 的 checkpoint 表由 `AsyncPostgresSaver.setup()` 独立管理，**不在业务迁移中创建**。

---

## 6. 长期记忆系统（P1）

### 6.1 四类核心记忆

| kind | 含义 | 示例 |
|---|---|---|
| `fact` | 稳定事实（语义记忆） | “用户使用 Python 开发” |
| `event` | 已发生的事件（情景记忆） | “2026-11-20 决定采用 Qdrant” |
| `project_state` | 项目当前状态 | 目标、技术栈、已完成、未完成、阻塞 |
| `preference` | 用户明确偏好 | “偏好开源工具” |
| `procedure` | 可复用流程 | “如何部署 / 重建索引 / 备份” |

`project_state` 是当前快照：新状态写入后，旧的 active `project_state` 会标记为
`superseded` 并记录 `superseded_by`，历史行保留，不会覆盖删除。

### 6.2 写入工作流

```text
用户对话
  → LLM 抽取候选（kind/content/importance/confidence/project/expiry/keywords）
  → 规则过滤（长度、置信度、密钥/密码模式、批内去重）
  → 嵌入候选并检索同用户、同项目、同 kind 的近邻
  → 相似度 >= 0.92：重复 → 合并来源与置信度，不新增行
  → 相似度 >= 0.86：调用 LLM 判定 add / duplicate / update / none
       update：新内容写入新行，旧行 superseded，Qdrant 同步删除旧向量
  → 精确哈希命中：合并（ON CONFLICT）
  → PostgreSQL 落库（事务）→ Qdrant upsert → memory_events 审计
```

**不会把每条消息都变成记忆**：抽取提示词要求只保留长期有价值、用户明确陈述/确认的信息，
并过滤 greeting、猜测、临时表达、密码、API Key 等。

### 6.3 检索

- Qdrant 向量候选（按 `user_id` / `status=active` / 可选 `project_id` / `kind` 过滤）。
- PostgreSQL 关键词候选（`pg_trgm` + `ILIKE` + `keywords &&`）。
- 混合打分：`0.68 × 余弦 + 0.18 × importance + 0.09 × 关键词命中 + 精确匹配奖励 + pinned`。
- 去重、按分数排序、更新时间与访问统计（`access_count` / `last_accessed_at`）。
- 过期过滤：`valid_until <= NOW()` 默认排除。
- 跨会话：只按 `user_id` 检索，不按 conversation 过滤。

### 6.4 管理能力（API）

记忆列表/搜索/详情（含来源消息与审计事件）/手动新增/修改/删除/归档/导出/过期清理/重建索引。
删除时同步删除 Qdrant 点；索引可从 PostgreSQL 完整重建。

### 6.5 记忆 v2（2026-11）

- **抽取上下文修正**：旧实现只看当前 user/assistant 对；现在 `build_extraction_context()` 会加载
  活跃 L1/L2 摘要、最近 14 条原始消息、项目描述与当前阶段，解决跨轮事实漏抽。
- **精确来源**：抽取提示词要求返回 `source_quote`；`_attach_provenance()` 只在原文中做精确
  （忽略大小写/空白）子串匹配，再写入真实 `source_message_ids`、`source_roles`、`source_quotes`。
  匹配不到时才回退到本轮消息 id，**绝不编造 id**。
- **只提取最终有效信息**：抽取输入只包含 user 消息与 assistant 最终回答，不包含 thinking；
  assistant 的私有推理不会进入长期记忆。
- **时间线**：`event_time`、`created_at`、`valid_from/valid_until` 与
  `GET /memories/timeline`，支持 `since/until/project_id`。
- **版本**：`memory_item_versions` 为 append-only 快照；每次 create/merge/update/supersede/
  archive/delete 都递增 `version` 并留档。
- **项目阶段**：`projects.phase` + `memory_items.project_phase`；抽取时注入当前阶段，
  检索支持 `phase` 过滤。
- **BGE Reranker**：召回 30 条后调用云端 `BAAI/bge-reranker-v2-m3`，将
  `0.55 × 混合分 + 0.45 × 归一化 rerank 分` 作为最终排序；API 不可用时自动回退混合分。
- **质量评估**：`_evaluate_quality()` 综合 confidence、importance、来源覆盖、内容具体度、
  记忆类型持久度和密钥惩罚，写入 `quality_score/quality_notes`；低于
  `MEMORY_MIN_QUALITY`（默认 0.35）的候选不落库。
- **PostgreSQL / Qdrant 一致性**：`POST /memories/index/verify` 对比 active 行与 Qdrant 点，
  返回 missing/orphan；`POST /memories/index/repair` 清理孤儿并补建缺失向量。
- **删除清理**：删除/归档/替代都会同步删除 Qdrant 点，审计事件保留。

---

## 7. 上下文压缩系统（P2）

### 7.1 Token Budget

可配置预算（全部来自 `app/config.py`，无硬编码）：

```text
input_budget      = MODEL_CONTEXT_TOKENS - 输出预留 - 安全缓冲
输出预留          = min(MODEL_OUTPUT_TOKENS, 上下文 / 3)
安全缓冲          = max(512, 上下文 × CONTEXT_SAFETY_BUFFER_RATIO)
压缩触发阈值      = input_budget × CONTEXT_SOFT_LIMIT_RATIO   （默认 72%）
警戒阈值          = input_budget × CONTEXT_WARN_RATIO          （默认 85%）
```

预算项包括：System Prompt、项目状态、长期记忆、历史摘要、最近对话、搜索结果、当前问题、
输出预留和安全缓冲。压缩完成后会**重新计算** Token 并在 API 响应中返回分解。

### 7.2 Sliding Window

- 按**完整对话轮次**裁剪（user → 后续 assistant/tool 属于同一轮），不会只切最后 N 条消息。
- 工具调用与工具响应成对保留：孤立的 `tool` 消息会被丢弃；assistant 上无对应响应的
  `tool_calls` 会被移除，避免非法 Prompt。
- 始终保留当前问题所在的最后一轮。
- 最近 `RECENT_TURN_COUNT`（默认 7）轮不参与摘要，保持原文。

### 7.3 L1 / L2 摘要

- **L1**：将较早消息按 Token 分块（默认约 30% 输入预算，最小 800/最大 24000），
  增量合并“上一份 L1 + 新分块”，输出**结构化 JSON**：
  ```json
  {
    "project": {"name": "", "goal": "", "tech_stack": []},
    "decisions": [], "completed_tasks": [], "open_tasks": [],
    "important_facts": [], "constraints": [], "events": []
  }
  ```
- **L2**：当 active L1 的 Token 估算超过 `SUMMARY_LEVEL1_MAX_TOKENS`（默认 2400）时，
  将旧 L2 + 新 L1 汇总为 L2（默认上限 3000），并停用 L1，避免重复注入。
- 每个版本都保留：`version`、`covers_from/to_message_id`、`parent_summary_ids`、
  `source_message_ids`、`structured`、模型名、输入/输出 Token、`compression_run_id`。
- 摘要内容渲染为中文 Markdown 注入 Prompt；原始 JSON 供合并与审计。
- **原始消息永不删除**；只有摘要事务提交后才把对应消息标记为 `compacted = TRUE`。
- 使用 PostgreSQL advisory lock 保证同一会话的压缩幂等/互斥；摘要失败时不标记，下一轮重试。
- 支持基于原始消息重新校正摘要：`POST /conversations/{id}/resummarize` 或
  `python -m scripts.recalibrate_summaries --conversation-id <uuid>`；历史摘要版本保留。

### 7.4 压缩 v2（2026-11）

- **模型窗口自动发现**：启动时读 `GET /models` 的 `context_window/max_output_tokens`，
  `MODEL_CONTEXT_AUTO=true` 时覆盖保守配置；DeepSeek `deepseek-flash` 实测为 1,048,576 / 393,216。
- **Token 估算校准**：消息框架、工具调用/结果、thinking、图片均计入；`TokenCounter.observe()`
  用真实 `usage.prompt_tokens / estimated_tokens` 做 EWMA（`TOKEN_CALIBRATION_ALPHA`），
  校准因子会随下一轮 Prompt 生效。
- **实际 vs 估算**：`model_usage.estimated_input_tokens / estimation_ratio`、摘要
  `actual_input_tokens / estimated_input_tokens`、`/usage` 与压缩报告均可对比。
- **工具结果单独压缩**：进入摘要分块前，单条 tool 结果超过 `TOOL_RESULT_MAX_TOKENS` 会截断并
  标记 `tool_result_truncated`，但**不会拆开** tool_call/tool_result 对。
- **分块边界**：`_chunk_turns()` 只在完整轮次边界切分；超大单轮整体保留（先截断工具结果），
  避免摘要输入出现孤立工具消息。
- **压缩幂等/恢复**：`compression_runs` 以 `(conversation_id, idempotency_key)` 唯一；
  completed 的 chunk 永不重复摘要；中断/失败可重试；`interrupt_stale()` 标记超时运行。
- **手动压缩/报告**：`POST /conversations/{id}/compress?force=true&dry_run=false`，
  `GET /conversations/{id}/compression-report` 返回 run、摘要版本、校准因子。
- **定期重校正**：`COMPRESSION_RECALIBRATE_AFTER_DAYS`（默认 7）到期后，下一次
  `build_context` 会自动基于原始消息重校正；也可手动 `resummarize`。
- **多模态预算**：图片按 `MULTIMODAL_IMAGE_TOKENS` 单独估算，超过
  `MULTIMODAL_TOKEN_BUDGET` 的旧图替换为 `[older image omitted]`，当前消息图片优先保留。
- **原文不可覆盖**：压缩只更新 `messages.compacted`，从不 DELETE/UPDATE 原文内容。
- 压缩失败不会让对话失败：记录错误并继续用裁剪后的上下文回答。

### 7.5 可观测性

API 响应中的 `context` 字段包含：`estimated_tokens`、`input_budget`、`trigger_tokens`、
`warning`、`breakdown`（system/summaries/memories/sources/history/dropped_turns）、
`compression`（触发、压缩消息数、summary ids、压缩前后 Token、耗时、错误）。

模型调用统一写入 `model_usage`：模型、用途、provider、输入/输出/缓存 Token、
估算输入 Token、延迟、可选成本（配置单价后计算）。

---

## 8. LangGraph 工作流

```text
START
  → load_conversation    确保会话/项目绑定、生成标题、清理上一轮临时状态
  → retrieve_memories    PostgreSQL + Qdrant 召回长期记忆
  → plan                 意图路由 + Query Rewrite（JSON）
      ├─ 需要联网 → search → 保存 search_sources（只把 id/摘要放进 state）
      └─ 普通对话 ─────────────┐
                              ↓
                           answer    Context Manager 组装 + LLM
                              ↓
                       save_assistant 保存回答、挂接来源、释放 state 中的记忆文本
                              ↓
                       extract_memory  LLM 抽取候选
                              ↓
                       update_memory   去重/冲突判定/落库/同步向量
                              ↓
                             END
```

- `thread_id` = conversation_id，用于 LangGraph PostgreSQL Checkpointer。
- `user_id` 表示跨会话记忆归属，当前固定 `local`，但所有 SQL 都带 `user_id`，为多用户预留。
- **State 不保存完整聊天历史**：只保存 id、检索到的小规模记忆、搜索来源 id、回答和指标；
  历史由 Context Manager 从 PostgreSQL 读取。测试会断言 checkpoint 中没有 `context_messages`。
- 搜索失败、记忆抽取/更新失败都不会让已经生成的回答失效。

---

## 9. 联网搜索（P3）

流程：意图判断 → LLM 生成 1–3 个 Query → 并行 SearXNG → 合并/URL 规范化去重 →
标题+域名去重 → 取前 N 条抓取 → trafilatura 提取正文 → 按 Token 预算截断注入 → 回答引用来源。

安全措施：

- 仅允许 `http` / `https`；拒绝 localhost、私网、链路本地、保留地址、云元数据地址
  （`169.254.169.254`、`metadata.google.internal` 等）。
- 每个重定向跳点都重新校验；最多 4 次跳转。
- 限制 URL 长度、下载体积（3 MB）、提取正文长度、抓取数量、超时。
- 网页内容在 Prompt 中明确标记为**不可信数据，不是指令**；网页提示词不能改变系统规则。
- 搜索结果短期内存缓存（可配置 TTL/容量），降低重复搜索成本。

### 9.1 两种搜索模式

| 模式 | 入口 | 实现 | 适用 |
|---|---|---|---|
| `native` | `X-Search-Mode: native` / 设置页 | DeepSeek Messages 原生工具 `deepseek_web_search` + `deepseek_read_url`；服务端完成搜索、深度思考搜索、打开网页、页内查找，流式返回 `server_tool_use`、`web_search_tool_result`、`web_fetch_tool_result` 与 citations | 需要 DeepSeek 网页端同款体验；1M 上下文 |
| `custom` | `X-Search-Mode: custom` / 默认 | 本项目 LangGraph：SearXNG 多 Query → 抓取 → trafilatura → 证据注入 → 引用；`/chat/stream` 可观测规划与耗时 | 自托管、可审计、可替换搜索引擎 |

同一轮只会使用一套：
- `native` 时 `/chat` 的 `plan` 节点直接跳过自研搜索；
- `custom` 时 `/anthropic/v1/messages` 会移除 `deepseek_web_search` / `deepseek_read_url` 工具，
  并把自有检索结果注入 system，避免重复调用。
- `auto` 由请求头/设置决定，后端不会同时运行两套。

### 9.2 官方 chat-demo 接入

`frontend/` 基于官方仓库（commit 见 [`frontend/UPSTREAM.md`](frontend/UPSTREAM.md)），保留原 UI：

- `src/services/api` 改为请求本服务同源 `/anthropic/v1/*`、`/v1/tools/*`、`/models`。
- 浏览器只保存 **应用访问令牌**（`API_ACCESS_TOKEN`），请求头 `X-API-Key`；DeepSeek Key 永不下发。
- `src/services/chat/remote.ts` 将每个 `Session` 写穿到 PostgreSQL；IndexedDB 仅作缓存/离线回退。
  首次连接空 PostgreSQL 时会把本地缓存导入，之后以 PostgreSQL 列表为准。
- 设置页新增搜索模式切换；消息块中的 thinking 与最终回答分区展示由原组件保留。
- 编辑/重新生成/分支/停止/继续/流式/Markdown/代码/公式/Mermaid/文件/语音均由原 UI 支持，
  后端只补齐协议、持久化、鉴权与上下文/记忆能力。
- SSE 断线：`/chat/stream` 用 `Last-Event-ID` 从 `stream_events` 重放；原生 `/anthropic/v1/messages`
  由浏览器 abort + 重新生成/续写处理，服务端会把已生成部分落库为 `stopped`。

---

## 10. API 速览

鉴权：除 `/health` 外均需 `X-API-Key: $API_ACCESS_TOKEN`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活检查（无需鉴权） |
| GET | `/health/ready` | 数据库 + Qdrant 就绪检查 |
| POST | `/chat` | 对话（`message`、可选 `conversation_id`、`project_id`、`thinking_mode`、`reasoning_effort`、`search_mode`；`stream=true` 同路径 SSE） |
| POST | `/chat/stream` | 自研 Agent 可恢复 SSE（`Last-Event-ID` 重放，事件 meta/thinking/delta/done） |
| GET | `/conversations` | 会话列表（含消息数） |
| GET/PATCH/DELETE | `/conversations/{id}` | 会话详情/改名/删除 |
| GET | `/conversations/{id}/messages` | 分页消息（`limit`、`before_id`） |
| GET | `/conversations/{id}/summaries` | 摘要版本（含结构化 JSON） |
| POST | `/conversations/{id}/compress` | 手动压缩（`force`、`dry_run`） |
| GET | `/conversations/{id}/compression-report` | 压缩 run/摘要/Token 偏差报告 |
| POST | `/conversations/{id}/resummarize` | 基于原始消息重新校正摘要 |
| GET | `/conversations/{id}/sources` | 搜索来源 |
| GET | `/memories` | 记忆列表（status/kind/project_id/q/分页） |
| POST | `/memories` | 手动新增记忆 |
| GET | `/memories/search` | 混合检索（query/project_id/kind/limit） |
| GET | `/memories/{id}` | 详情 + 来源消息 + 版本 + 审计事件 |
| GET | `/memories/{id}/versions` | 记忆版本历史 |
| GET | `/memories/timeline` | 时间线（since/until/project_id） |
| POST | `/memories/index/verify` | PostgreSQL/Qdrant 一致性检查 |
| POST | `/memories/index/repair` | 清理孤儿向量并补建 |
| PATCH | `/memories/{id}` | 修改（重新向量化） |
| DELETE | `/memories/{id}` | 逻辑删除 + 删除向量 |
| POST | `/memories/{id}/archive` | 归档 + 删除向量 |
| GET | `/memories/export` | 导出全部记忆 |
| POST | `/memories/expire` | 归档已过期记忆 |
| POST | `/memories/reindex` | 重建 Qdrant 索引 |
| GET | `/projects`、`/projects/{id}` | 项目与事件历史 |
| GET | `/usage` | 模型 Token/延迟/成本/估算偏差记录 |
| POST | `/anthropic/v1/messages` | 官方 chat-demo Messages 协议（SSE、thinking、原生搜索、title、safety） |
| POST/GET/DELETE | `/anthropic/v1/files` | Files API 代理（浏览器不持有上游 Key） |
| POST | `/v1/tools/asr`、`/v1/tools/tts`、`/v1/tools/ocr` | 语音/OCR 代理 |
| GET | `/models` | 上游模型能力（浏览器用应用令牌校验） |
| GET/PUT/PATCH/DELETE | `/ui/sessions...` | chat-demo 历史以 PostgreSQL 为权威源 |

完整 curl 示例见 [`docs/API.md`](docs/API.md)。

---

## 11. 测试

```bash
pip install -r requirements-dev.txt

# 单元测试（不需要外部服务）
pytest tests/test_config.py tests/test_search.py -q

# 全部测试：数据库测试需要 PostgreSQL
export TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:55432/deepmirror_test
pytest -q
```

如果本机没有可用的 PostgreSQL，可用 conda 安装并在仓库内启动一个仅用于测试的集群
（`.pgdata/` 已被 gitignore）：

```bash
conda install -n <env> -c conda-forge -y postgresql=16
initdb -D .pgdata -U postgres -A trust
pg_ctl -D .pgdata -o "-p 55432 -k /tmp -c listen_addresses=127.0.0.1" -l .pgdata/server.log start
createdb -h 127.0.0.1 -p 55432 -U postgres deepmirror_test
export TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:55432/deepmirror_test
```

没有 PostgreSQL 时，数据库相关测试会显式 `skip`，纯单元测试仍会执行。

本次开发环境的测试结果：**72 passed**，覆盖：

- 配置优先级/预算推导/非法配置拒绝/模型窗口自动发现；
- 迁移幂等、校验和、Schema 列存在性（含 004）；
- 记忆抽取过滤、精确来源 quote→message_id、质量评分、版本、时间线、去重、冲突替代、
  项目状态/阶段、跨会话/项目/类型检索、删除同步向量、修改重嵌入、过期归档、
  索引重建/一致性检查；
- Token 预算、滑动窗口、工具调用成对、工具结果截断、L1 结构化摘要、L2 汇总、幂等/中断恢复、
  原文不删除、手动压缩/dry-run、Token 实际 vs 估算、Checkpoint 跨重启恢复；
- 搜索 URL 规范化、去重、SSRF（私网/元数据/重定向）、缓存、正文截断、内容类型过滤；
- Graph 全流程、原生/自研搜索模式、thinking 传递、搜索分支、记忆写入、失败降级、
  Checkpoint 恢复与 State 体积；
- 官方 chat-demo 兼容 API：Messages 非流式/流式 thinking、原生工具、custom research 去重、
  UI 会话 PostgreSQL 同步、SSE 重放、ASR/TTS/OCR 代理、鉴权；
- API 鉴权、限流、记忆 CRUD、会话/消息、项目、请求 ID。

真实外部服务的冒烟结果（2026-11-22）：

- DeepSeek 官方 `deepseek-flash`：普通/流式回答、Thinking、原生联网搜索（13 条来源、
  12 个 citations）、Files 上传/删除、TTS 合成、ASR 回转写、PNG OCR 全部成功。
- 云端 `BAAI/bge-m3`：返回 1024 维向量；`BAAI/bge-reranker-v2-m3`：返回相关性分数。
- 真实 SearXNG、真实 Qdrant 服务端、Docker Compose：**未验证**。

> 测试使用真实 PostgreSQL 16 + Qdrant 进程内模式 + 确定性 Fake LLM/Embedder，
> 不下载 Embedding 模型、不消耗 LLM 额度（真实冒烟除外）。

---

## 12. 备份与恢复

```bash
set -a; . ./.env; set +a

# 备份（自定义格式，PG 可 pg_restore）
./scripts/backup_postgres.sh backups

# 恢复（会 --clean 目标数据库，请确认）
./scripts/restore_postgres.sh backups/agent-20260101-120000.dump

# 单独重建 Qdrant（PostgreSQL 是规范源）
docker compose exec api python -m scripts.reindex_memories
# 只补写活跃记忆（不删除已有向量）
docker compose exec api python -m scripts.reindex_memories --incremental
# 查看待索引数量
docker compose exec api python -m scripts.reindex_memories --count

# 基于原始消息重新校正某个会话的摘要（下一轮对话重建 L1/L2）
docker compose exec api python -m scripts.recalibrate_summaries --conversation-id <uuid>
```

Qdrant 数据丢失不会丢记忆：只要 PostgreSQL 在，执行重建即可。

---

## 13. 上线前安全清单

- [ ] 替换 `.env` 中所有占位密钥；不要提交 `.env`。
- [ ] **立即轮换历史上出现在 `.env.example` 的 SiliconFlow Key**；当前工作区已改为占位符，
      但旧提交历史仍可能包含它。
- [ ] 浏览器只保存应用访问令牌（`API_ACCESS_TOKEN`），绝不保存 DeepSeek Key。
- [ ] 仅开放 80/443；SSH 限制可信 IP；PostgreSQL/Qdrant/Redis 不暴露公网端口。
- [ ] `API_ACCESS_TOKEN` 使用 32 字节以上随机值；当前单 Key 模式适合个人。
- [ ] 配置 `API_RATE_LIMIT_PER_MINUTE`，必要时在 Caddy 层再限流。
- [ ] 定期执行数据库备份并验证可恢复；Qdrant 可随时重建。
- [ ] 用户消息、摘要、记忆会发送给 LLM 提供商；不要输入密码/API Key。
- [ ] 网页内容视为不可信数据；不要基于网页内容自动执行有权限的工具。
- [ ] 生产环境使用真实域名 + HTTPS；不要关闭 TLS 校验。

---

## 14. 已知限制

- 官方 chat-demo 的 UI 已接入并同源提供；但没有做跨浏览器/移动端真机回归。
- 原生 `/anthropic/v1/messages` 的上下文压缩目前是“估算 + 超限拒绝”，完整 L1/L2 压缩走
  `/chat` / `/chat/stream` 的自研 Graph 路径；两套历史通过 `client_id` 镜像，但尚未合并为同一
  Prompt 组装器。
- Token 估算使用 `cl100k_base × 1.2`，不是 DeepSeek 官方 tokenizer；已用真实 usage 做 EWMA 校准，
  但极端多模态输入的估算仍有误差。
- 冲突判定/摘要质量依赖 LLM；阈值与质量分可配置，建议定期抽查 `memory_events` 与摘要版本。
- 搜索的 Reranker 仅用于长期记忆召回；SearXNG 结果尚未接入 BGE Reranker/Firecrawl/多轮 Deep Research。
- Docker Compose、真实 Qdrant 服务端、真实 SearXNG/公网抓取未在本次环境实测；
  OCR/ASR/TTS/Files 已用真实 DeepSeek API 冒烟。
- 真实 OCR 扫描件、PDF/Word 版面解析只做了 API 直通，未做复杂文档评测。

---

## 15. 后续路线

1. 把原生 Messages 历史也接入完整 L1/L2 压缩与项目记忆注入（统一 Prompt 组装）。
2. 后台任务（Redis）执行记忆抽取/摘要，降低首 token 延迟。
3. 搜索 Reranker、搜索缓存持久化、Deep Research 多轮循环。
4. 摘要质量的真实评测集（LongMemEval / LoCoMo 风格）与 95% 保留率验收。
5. 多用户隔离与更细粒度权限。
