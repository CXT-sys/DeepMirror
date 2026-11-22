# Personal Research Agent（个人长期记忆 AI Agent）

面向个人使用的 AI Agent 后端：DeepSeek / OpenAI 兼容 API 负责推理，LangGraph 编排工作流，
PostgreSQL 保存规范数据，Qdrant 提供可重建的长期记忆向量索引，SearXNG + Trafilatura 负责联网检索。

> 本版本在原有 starter 基础上升级，重点实现 **长期记忆系统（P1）** 和 **上下文压缩系统（P2）**，
> 并完成 **P0 可运行性** 与 **P3 联网搜索** 的加固。原始数据库结构、公开类名和 API 路径均保持兼容，
> 所有结构变更通过编号迁移脚本完成。

---

## 1. 当前完成度（诚实标注）

| 阶段 | 内容 | 状态 | 验证方式 |
|---|---|---|---|
| P0 | 依赖修正、配置化、数据库迁移机制、Docker Compose、健康检查 | ✅ 已完成 | `compileall`、YAML 解析、真实 PostgreSQL 16 迁移 |
| P0 | PostgreSQL 持久化 / LangGraph Checkpoint 保存与恢复 | ✅ 已完成 | 真实 PostgreSQL 集成测试（`tests/test_graph.py`） |
| P0 | LLM API 调用 | ✅ 测试平台已验证 | SiliconFlow `Qwen/Qwen2.5-7B-Instruct` 真实调用成功；**DeepSeek 官方 Key 未实测** |
| P0 | Qdrant 连接 | ⚠️ 部分验证 | 使用 Qdrant 官方 `AsyncQdrantClient(location=":memory:")` 进程内模式完成全部记忆测试；**未连接真实 Qdrant 服务端** |
| P1 | 记忆抽取、分类、去重、冲突、检索、CRUD、索引重建、过期 | ✅ 已完成 | 真实 PostgreSQL + Qdrant local + Fake LLM（13 项测试），另有真实 LLM 抽取冒烟 |
| P2 | Token Budget、Sliding Window、L1/L2 结构化摘要、自动压缩、指标、摘要重校正 | ✅ 已完成 | 真实 PostgreSQL + Fake LLM（14 项上下文测试 + 5 项 Graph 测试），含 120 轮长对话压缩测试 |
| P3 | SearXNG、Query 规划、并行搜索、去重、抓取、引用、缓存、SSRF | ✅ 代码与测试完成 | `httpx.MockTransport` 模拟 SearXNG/网页（8 项测试）；**未连接真实 SearXNG/公网实测** |
| — | Docker Compose 实际启动 | ❌ 未验证 | 当前开发环境没有 Docker Engine |

**不要**把“单元/集成测试通过”理解为“已在生产 Docker 环境端到端运行”。上线前请按第 12 节逐项验证。

测试结果（本次开发环境）：

```text
58 passed in 14.63s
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
| Embedding | FastEmbed（本地 CPU） | 默认多语言 MiniLM，模型可配置 |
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
│   ├── memory.py            # 记忆抽取/分类/去重/冲突/检索/管理
│   ├── embeddings.py        # FastEmbed 封装（可注入 Fake 供测试）
│   ├── search.py            # SearXNG + trafilatura + SSRF 防护 + 缓存
│   ├── llm.py               # OpenAI 兼容客户端 + usage 记录
│   ├── telemetry.py         # Token/延迟/成本记录
│   └── utils.py             # JSON 解析、哈希、关键词等工具
├── sql/
│   ├── 001_init.sql         # 原始基线 Schema（保留不动）
│   ├── 002_memory_enhancements.sql
│   └── 003_context_compression.sql
├── scripts/
│   ├── reindex_memories.py  # 从 PostgreSQL 重建 Qdrant
│   ├── expire_memories.py   # 归档过期记忆
│   ├── recalibrate_summaries.py # 基于原始消息重校正摘要
│   ├── backup_postgres.sh
│   └── restore_postgres.sh
├── tests/                   # 58 项单元/集成测试 + Fake LLM/Embedder/WebSearch
├── docs/                    # 架构、API、开发记录
├── docker-compose.yml
├── Dockerfile
├── requirements.txt / requirements-dev.txt
└── .env.example
```

---

## 4. 部署与启动

### 4.1 前置条件

- Linux 服务器（建议 8 vCPU / 16 GB RAM 起，Embedding 在 CPU 上跑）。
- Docker Engine + Docker Compose Plugin。
- 域名（生产环境）或 `localhost`（本地）。
- LLM API Key；测试阶段可使用 SiliconFlow 的 `TEST_API_KEY`。

### 4.2 配置环境变量

```bash
cp .env.example .env
openssl rand -hex 32   # 可分别用于数据库密码、SearXNG secret、API token
```

至少修改：

- `DEEPSEEK_API_KEY`（生产）或保留占位并填写 `TEST_API_KEY`（测试平台自动生效）
- `POSTGRES_PASSWORD` 与 `DATABASE_URL`（两者密码必须一致）
- `SEARXNG_SECRET`
- `API_ACCESS_TOKEN`
- `DOMAIN`
- `MODEL_CONTEXT_TOKENS`（按实际模型上下文窗口设置）

> 配置优先级：`DEEPSEEK_API_KEY` 有效时用 DeepSeek；为空或仍是 `replace-*` 占位时自动使用
> `TEST_API_KEY` + `TEST_BASE_URL`。日志只打印 provider 名称，不打印 Key。

### 4.3 启动

```bash
docker compose config          # 检查展开后的配置
docker compose up -d --build
docker compose ps
docker compose logs -f api
curl -sS http://localhost/health
```

首次启动 FastEmbed 会下载 Embedding 模型到 `fastembed_models` volume；若下载失败，容器仍会启动，
但首次记忆写入会报错，需要配置代理或预先放置模型。

### 4.4 本地（非 Docker）运行

```bash
conda create -n agent python=3.12 -y
conda activate agent
pip install -r requirements-dev.txt
cp .env.example .env             # 修改 DATABASE_URL 等
# 需要一个可访问的 PostgreSQL；Qdrant 可用本地服务或 QDRANT_LOCAL_PATH=":memory:"（仅调试）
uvicorn app.main:app --host 0.0.0.0 --port 8000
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

已有数据库升级时，应用启动会自动补齐 002/003，**不会删除或重建用户数据**。

新增迁移示例：

```sql
-- sql/004_add_something.sql
ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS example TEXT;
```

所有迁移必须幂等（`IF NOT EXISTS` / `COALESCE`），因为基线迁移也会在旧库上重放一次。

### 5.3 002 / 003 新增内容

| 迁移 | 内容 |
|---|---|
| `002_memory_enhancements.sql` | `memory_items.superseded_by / source_conversation_id / access_count / last_accessed_at / embedding_model / keywords / is_pinned`；`memory_events` 审计表；`pg_trgm` 模糊检索索引；项目/状态/更新时间索引 |
| `003_context_compression.sql` | `conversation_summaries.structured / source_message_ids / model / input_tokens / output_tokens / compression_run_id`；`conversations.project_id / metadata`；`model_usage.cached_input_tokens / provider` |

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
- 压缩失败不会让对话失败：记录错误并继续用裁剪后的上下文回答。

### 7.4 可观测性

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

---

## 10. API 速览

鉴权：除 `/health` 外均需 `X-API-Key: $API_ACCESS_TOKEN`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活检查（无需鉴权） |
| GET | `/health/ready` | 数据库 + Qdrant 就绪检查 |
| POST | `/chat` | 对话（`message`、可选 `conversation_id`、`project_id`） |
| GET | `/conversations` | 会话列表（含消息数） |
| GET/PATCH/DELETE | `/conversations/{id}` | 会话详情/改名/删除 |
| GET | `/conversations/{id}/messages` | 分页消息（`limit`、`before_id`） |
| GET | `/conversations/{id}/summaries` | 摘要版本（含结构化 JSON） |
| POST | `/conversations/{id}/resummarize` | 基于原始消息重新校正摘要 |
| GET | `/conversations/{id}/sources` | 搜索来源 |
| GET | `/memories` | 记忆列表（status/kind/project_id/q/分页） |
| POST | `/memories` | 手动新增记忆 |
| GET | `/memories/search` | 混合检索（query/project_id/kind/limit） |
| GET | `/memories/{id}` | 详情 + 来源消息 + 审计事件 |
| PATCH | `/memories/{id}` | 修改（重新向量化） |
| DELETE | `/memories/{id}` | 逻辑删除 + 删除向量 |
| POST | `/memories/{id}/archive` | 归档 + 删除向量 |
| GET | `/memories/export` | 导出全部记忆 |
| POST | `/memories/expire` | 归档已过期记忆 |
| POST | `/memories/reindex` | 重建 Qdrant 索引 |
| GET | `/projects`、`/projects/{id}` | 项目与事件历史 |
| GET | `/usage` | 模型 Token/延迟/成本记录 |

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

本次开发环境的测试结果：**58 passed**，覆盖：

- 配置优先级/预算推导/非法配置拒绝；
- 迁移幂等、校验和、Schema 列存在性；
- 记忆抽取过滤、去重、冲突替代、项目状态、事件、跨会话/项目/类型检索、删除同步向量、
  修改重嵌入、过期归档、索引重建、来源与审计；
- Token 预算、滑动窗口、工具调用成对、L1 结构化摘要、L2 汇总、幂等、失败回退、摘要重校正、
  120 轮/240 条消息长对话预算与事实保留、Checkpoint 跨重启恢复、摘要重校正；
- 搜索 URL 规范化、去重、SSRF（私网/元数据/重定向）、缓存、正文截断、内容类型过滤；
- Graph 全流程、搜索分支、记忆写入、失败降级、Checkpoint 恢复与 State 体积；
- API 鉴权、限流、记忆 CRUD、会话/消息、项目、请求 ID。

真实外部服务的冒烟结果（本次开发环境）：

- SiliconFlow `Qwen/Qwen2.5-7B-Instruct` 普通调用：成功返回“你好”。
- 真实 LLM 记忆抽取 + 写入 + 结构化摘要：成功（抽取 1 条 procedure，写入 1 条，L1 JSON 包含 decisions）。
- 真实 SearXNG、真实 Qdrant 服务端、Docker Compose、DeepSeek 官方 API：**未验证**。

> 测试使用真实 PostgreSQL 16 + Qdrant 进程内模式 + 确定性 Fake LLM/Embedder，
> 不下载 Embedding 模型、不消耗 API 额度。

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
- [ ] 仅开放 80/443；SSH 限制可信 IP；PostgreSQL/Qdrant/Redis 不暴露公网端口。
- [ ] `API_ACCESS_TOKEN` 使用 32 字节以上随机值；当前单 Key 模式适合个人。
- [ ] 配置 `API_RATE_LIMIT_PER_MINUTE`，必要时在 Caddy 层再限流。
- [ ] 定期执行数据库备份并验证可恢复；Qdrant 可随时重建。
- [ ] 用户消息、摘要、记忆会发送给 LLM 提供商；不要输入密码/API Key。
- [ ] 网页内容视为不可信数据；不要基于网页内容自动执行有权限的工具。
- [ ] 生产环境使用真实域名 + HTTPS；不要关闭 TLS 校验。

---

## 14. 已知限制

- 没有 Web UI、流式输出、文件上传、后台任务 worker、多租户认证。
- Token 估算使用 `cl100k_base × 1.2`，不是 DeepSeek 官方 tokenizer；已持久化真实 usage 供校准。
- 冲突判定的质量依赖 LLM；启发式阈值可配置，但建议定期抽查 `memory_events`。
- 超过 L2 上限的极长历史会在后续轮次继续被压缩，但不保证无限期保留每个细节。
- 搜索未接入 Reranker、Firecrawl、多轮 Deep Research；JS 渲染页面可能抓取不完整。
- Docker Compose、真实 Qdrant 服务端、真实 SearXNG、DeepSeek 官方 API 在本次环境未实测。

---

## 15. 后续路线

1. SSE 流式输出与 Web UI。
2. 后台任务（Redis）执行记忆抽取/摘要，降低请求延迟。
3. Reranker、搜索缓存持久化、Deep Research 多轮循环。
4. 摘要质量的真实评测集（LongMemEval / LoCoMo 风格）与 95% 保留率验收。
5. 多用户隔离与更细粒度权限。
