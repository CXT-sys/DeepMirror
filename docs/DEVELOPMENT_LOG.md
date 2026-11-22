# 开发记录与阶段验收报告

本文件记录 P0 → P1 → P2 → P3 的实施范围、修改文件、核心设计、每阶段执行的检查与结果，
以及**未验证项**。仓库初始状态不是 git 仓库，因此无法提供 `git diff`；变更以文件清单与
兼容性说明为准。

开发环境：

- Linux（WSL2 Ubuntu），Python 3.12.7（conda 环境 `all-in-rag`）。
- PostgreSQL 16.16（conda 安装，本地测试集群）。
- Qdrant：`AsyncQdrantClient(location=":memory:")` 进程内模式。
- 无 Docker Engine；无 SearXNG 服务；无真实 Qdrant 服务端。
- LLM：SiliconFlow `Qwen/Qwen2.5-7B-Instruct` 用于真实冒烟；DeepSeek 官方 Key 未提供。

---

## P0 —— 可运行性与兼容基础

### 修改文件

| 文件 | 变更 |
|---|---|
| `app/config.py` | 全量配置化；支持 `TEST_API_KEY/TEST_BASE_URL` 自动回退；预算推导；占位 Key 校验；非法配置拒绝；公开配置摘要不含密钥 |
| `app/database.py` | 新增编号迁移运行器（`schema_migrations` + SHA-256 校验和 + advisory lock）；保留 `initialize_database` / `ensure_conversation` / `insert_message` 兼容接口 |
| `sql/002_memory_enhancements.sql`、`sql/003_context_compression.sql` | 增量 Schema，幂等；基线 `001_init.sql` 不动 |
| `app/llm.py` | OpenAI 兼容客户端；usage/延迟记录；JSON 模式失败回退；无密钥泄露日志 |
| `app/telemetry.py` | Token/延迟/成本采集，失败静默 |
| `app/repositories.py` | 会话/消息/摘要/项目/来源/用量数据访问层 |
| `app/tokenizer.py` | 统一 Token 估算，支持 tool_calls |
| `app/main.py` | 生命周期、鉴权、限流、请求 ID、健康检查、全部 API |
| `docker-compose.yml` | API healthcheck、Caddy 依赖健康状态、`init: true` |
| `Dockerfile` | 非 root、curl 健康检查、`PYTHONPATH` |
| `requirements.txt` / `requirements-dev.txt` | 版本范围修正并可解析 |
| `.env.example` | 全部新增配置与测试平台说明 |
| `tests/` | 测试骨架、Fake LLM/Embedder/WebSearch、配置/迁移测试 |

### 核心设计

- **不重写基线 Schema**；所有变更走迁移，旧库启动时自动升级。
- LangGraph 状态不保存完整历史（见 P2），Checkpoint 单独由 `AsyncPostgresSaver` 管理。
- 配置优先级：有效 `DEEPSEEK_API_KEY` → DeepSeek；否则 `TEST_API_KEY` → SiliconFlow。
- 启动时快速失败：API Token / LLM Key 缺失或仍是占位符。

### 检查与结果

```text
python -m compileall -q app scripts        → 通过
python -c "import app.main"                → 通过
python -m pip install --dry-run -r requirements.txt → 依赖可解析
YAML 解析 docker-compose.yml / searxng settings.yml → 通过
真实 PostgreSQL 迁移执行两次 → 第一次 [1,2,3]，第二次 []（幂等）
应用 lifespan 冒烟（Qdrant local + 真实 PostgreSQL）→ /health 200、/health/ready 200、未鉴权 401、鉴权 200
真实 LLM 调用（SiliconFlow Qwen2.5-7B）→ 成功
端到端 /chat（真实 LLM + 真实 PG + Qdrant local + Fake Embedding）→ 200
  messages(user+assistant) 写入；model_usage 记录 3 次调用（planning/answer/extraction）
```

**P0 当时未验证**：`docker compose config` / `docker compose up`（无 Docker）；真实 Qdrant 服务端连接；
DeepSeek 官方 API（当时无 Key，P4 已实测）；FastEmbed 模型真实下载（后续改为云端 Embedding）。

---

## P1 —— 长期记忆系统

### 修改/新增文件

- `app/memory.py`：重写为 P1 版本，保留 `MemoryManager`、`extract_and_store`、`search`、
  `delete_memory` 等旧接口。
- `sql/002_memory_enhancements.sql`、`app/repositories.py`（项目/事件/审计）。
- `app/utils.py`：JSON 解析、归一化、内容哈希、关键词。
- `app/embeddings.py`：批量嵌入 + 可注入 `Embedder` 协议。
- `scripts/reindex_memories.py`、`scripts/expire_memories.py`。
- `tests/test_memory.py`（13 项）。

### 核心设计

- 抽取：LLM 只输出长期有价值、用户明确陈述/确认的信息；规则过滤密钥/密码/短内容/低置信度。
- 分类：fact / event / project_state / preference / procedure；技术选型归 fact/project_state。
- 去重：`UNIQUE(user_id, content_hash)` + 相似度 ≥ 0.92 合并来源。
- 冲突：相似度 ≥ 0.86 时 LLM 判定 `add/duplicate/update/none`；update 写入新行，
  旧行 `superseded` 并记录 `superseded_by`，Qdrant 删除旧向量；LLM 失败时启发式回退。
- 项目状态：同一项目只保留一个 active `project_state`，历史保留；事件写入 `project_events`。
- 检索：向量 + `pg_trgm` 关键词混合评分，支持 user/project/kind/时间/状态过滤，
  访问统计，过期过滤，跨会话。
- 管理：列表、详情（来源消息 + 审计事件）、新增、修改（重嵌入）、删除/归档（同步向量）、
  导出、过期归档、索引重建。
- `memory_events` 记录 created/updated/merged/superseded/archived/deleted。

### 检查与结果

```text
pytest tests/test_memory.py -q → 14 passed
真实 LLM 抽取 + 写入冒烟 → 抽取 1 条、写入 1 条成功
```

覆盖：过滤密钥/短内容/低置信度、批内去重、精确重复合并、LLM 近似重复合并、
冲突替代与旧向量删除、项目状态替代、项目事件、跨会话/项目/类型检索、删除同步、
来源与审计、修改重嵌入、过期归档、索引重建。

---

## P2 —— 上下文压缩系统

### 修改/新增文件

- `app/context_manager.py`：重写；保留 `ContextManager`、`TokenCounter`、`SYSTEM_BASE` 导入兼容。
- `app/summarizer.py`：结构化摘要 Schema、L1/L2 提示词、合并、Markdown 渲染。
- `app/repositories.py`：摘要版本、覆盖区间、结构化 JSON、来源消息、模型用量字段。
- `app/graph.py`：重构为完整工作流；State 不再保存历史消息。
- `app/main.py`：对话 API 返回上下文指标；新增会话/摘要 API。
- `sql/003_context_compression.sql`。
- `tests/test_context_manager.py`（14 项）、`tests/test_graph.py`（5 项）。

### 核心设计

- 预算公式与阈值全部配置化（72% 触发、85% 警戒、8% 安全缓冲、输出预留）。
- 完整轮次滑动窗口；工具调用/响应成对清理。
- L1 增量结构化摘要；超过 2400 tokens 汇总为 L2；版本、覆盖区间、父摘要、来源消息全部持久化。
- 先写摘要、后标记 `compacted`；失败不标记；advisory lock 保证幂等互斥。
- 超预算处理顺序：压缩 → 裁剪轮次 → 去记忆 → 去搜索证据 → 去 L1 → 422。
- 压缩前后 Token、耗时、错误写入响应；LLM usage 写入 `model_usage`。
- 摘要重校正：`SummaryRepository.reset_for_recompaction` + `scripts/recalibrate_summaries.py` +
  `POST /conversations/{id}/resummarize`，保留历史版本、原始消息不删除。
- 记忆/搜索/上下文构建耗时写入响应指标与 assistant metadata。
- 长对话测试：12 轮 × 5 组（共 120 条消息）连续构建上下文，以及 120 轮（240 条消息）单次压缩；
  预算始终满足、原文无删除、早期 FACT 仍存在于摘要版本中。
- Checkpoint 跨重启恢复测试：销毁并重建 Graph/Saver 后继续同一 thread，历史仍可加载。

### 检查与结果

```text
pytest tests/test_context_manager.py -q → 14 passed
pytest tests/test_graph.py -q          → 5 passed
真实 LLM 结构化摘要冒烟 → JSON 键完整，decisions 正确
```

**未验证**：真实模型的摘要压缩质量与 95% 保留率（需真实评测集，不能用 Fake 结果代替）。

---

## P3 —— 联网搜索

### 修改/新增文件

- `app/search.py`：SearXNG 并行搜索、Query 去重、URL 规范化、结果去重、抓取、
  trafilatura 提取、缓存、SSRF 防护、大小/超时限制。
- `app/graph.py`：意图路由 + Query 规划；搜索结果写入 `search_sources`，State 只保留 id/摘要。
- `app/main.py`：来源查看接口；回答追加“来源”链接。
- `tests/test_search.py`（8 项）。

### 核心设计

- 最多 `SEARCH_MAX_QUERIES` 个 Query 并行；`SEARCH_MAX_RESULTS` / `SEARCH_MAX_FETCH` 限制。
- URL 规范化：小写 host、去 fragment、去 utm 等跟踪参数、去重复斜杠/末尾斜杠。
- 标题 + 域名去重；按查询排名加权得分。
- SSRF：仅 http/https；拒绝私网/环回/链路本地/保留/组播/云元数据地址；
  每个重定向跳点重新校验；限制 3MB 下载、4 次跳转、正文长度、超时。
- 网页内容标记为不可信数据；提示词注入不能改变系统规则。
- 进程内 TTL 缓存，避免同一轮/重复查询重复请求。

### 检查与结果

```text
pytest tests/test_search.py -q → 8 passed
```

覆盖：URL 规范化、私网/元数据/混合 DNS 拒绝、去重与抓取数量、缓存命中、重定向到内网被拒、
正文截断、非 HTML 内容跳过。

**未验证**：真实 SearXNG 服务、真实公网抓取、真实 Reranker（未实现）。

---

## P4 —— 官方 chat-demo / 多协议 / 记忆与压缩 v2（2026-11）

### 修改/新增文件

- 新增：`app/official_chat.py`、`app/security.py`、`app/model_profile.py`、
  `sql/004_official_chat.sql`、`tests/test_official_chat.py`、`frontend/`（官方 chat-demo fork）。
- 修改：`app/llm.py`（Messages/Responses/Chat/Stream/Files/ASR/TTS/OCR）、
  `app/graph.py`（thinking/search_mode/SSE/usage/原生来源）、`app/main.py`（路由、CORS、
  压缩/时间线/索引 API、静态前端）、`app/memory.py`（来源/版本/质量/时间线/Reranker/一致性）、
  `app/context_manager.py`（工具结果压缩、turn 边界分块、compression_runs、多模态预算）、
  `app/embeddings.py`（云端 Embedding + BGE Reranker）、`app/tokenizer.py`（校准/多模态）、
  `app/summarizer.py`（actual/estimated tokens）、`app/repositories.py`（版本/压缩 run/客户端消息）、
  `app/config.py`、`.env.example`、`Dockerfile`、`requirements.txt`。

### 核心设计

1. 浏览器只持应用令牌；`/anthropic/v1/*` 由后端注入 DeepSeek Key，流式字节原样透传。
2. `MessageStreamAccumulator` 保留 thinking/signature/server tool/citations；结束时写
   `messages` 镜像、`search_sources`、`model_usage`，并异步抽取长期记忆。
3. `X-Search-Mode: native|custom`；custom 移除原生工具并注入 SearXNG 证据，避免双搜索。
4. UI 历史以 `conversations.metadata.client_state` 为权威，`messages.client_id` 幂等镜像；
   IndexedDB 只做缓存，首次空库时导入本地缓存。
5. 记忆抽取加载摘要/最近消息/项目阶段；`source_quote` 精确解析到 `source_message_ids/
   source_roles/source_quotes`；`memory_item_versions` 版本化；`BGEAPIReranker` 重排；
   质量评分；`/memories/index/verify|repair` 一致性检查。
6. 压缩按完整轮次分块、工具结果单独截断、`compression_runs` 幂等/恢复、手工压缩与报告；
   原文永不删除。
7. `/chat/stream` 可恢复 SSE：`stream_runs`/`stream_events` + `Last-Event-ID` 重放；
   客户端断开时落库 `stopped`。
8. 启动时读 `/models` 自动设置上下文窗口；`TokenCounter.observe()` 用真实 usage 校准估算。

### 检查与结果

```text
python -m compileall -q app tests → 通过
pytest -q                         → 72 passed
pnpm type / pnpm build (frontend) → 通过
真实 DeepSeek deepseek-flash:
  - 普通/流式/Thinking          → 成功
  - 原生搜索（13 来源/12 引用） → 成功
  - Files 上传/删除             → 成功
  - TTS → WAV → ASR            → 成功回转写
  - PNG OCR                    → 成功识别
真实 SiliconFlow:
  - BAAI/bge-m3 1024 维         → 成功
  - BAAI/bge-reranker-v2-m3     → 成功返回分数
```

**未验证**：真实 Qdrant 服务端、真实 SearXNG/公网抓取、Docker Compose 实际构建启动、
FastEmbed 本地回退下载（已改为 opt-in，默认不下载）。

---

## 最终全量检查

```text
python -m compileall -q app scripts tests → 通过
pytest -q                                 → 72 passed
frontend pnpm type / pnpm build            → 通过
```

尚未执行（环境限制）：`docker compose config`、`docker compose up`、真实 Qdrant 服务端、
真实 SearXNG、真实 OCR、Docker 镜像构建。

## 兼容性结论

- `sql/001_init.sql` 未修改；002/003/004 仅新增列/表/索引，旧数据不删除、不重建。
- 公开类名/方法保留：`ContextManager.build_context`、`MemoryManager.extract_and_store/search/delete_memory`、
  `DeepSeekClient.complete/complete_json`、`build_graph(...)` 旧参数顺序不变（新增可选参数）。
- API 旧响应字段保留（`conversation_id`、`answer`、`memories_saved`、`search_sources`、
  `estimated_context_tokens`、`input_budget`），新增字段为可选扩展。
- 旧 `.env` 变量继续生效（`MODEL_CONTEXT_TOKENS`、`CONTEXT_SOFT_LIMIT_RATIO`、`RECENT_MESSAGE_COUNT` 等）。
- 旧 `FastEmbedder` 类保留，但默认 Embedding 改为云端；需显式 `EMBEDDING_PROVIDER=local` 才本地加载。
