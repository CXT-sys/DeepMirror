# 系统架构说明

本文档描述 DeepMirror（Personal Research Agent）在 P0–P4 阶段的最终架构、数据流、
关键设计决策与兼容性约定。2026-11 新增官方 chat-demo 兼容层、多协议 LLM 适配、
云端 Embedding/Reranker、原生/自研双搜索模式与可恢复 SSE，详见第 10 节。

## 1. 分层

```text
┌────────────────────────────────────────────────────────────┐
│ 用户交互层（FastAPI）                                       │
│ /chat  /conversations  /memories  /projects  /usage  /health│
│ 鉴权(X-API-Key) · 限流 · 请求 ID · 统一错误响应              │
└──────────────────────────┬─────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────┐
│ Agent 编排层（LangGraph）                                   │
│ load_conversation → retrieve_memories → plan                │
│   ├─ search → search_sources                                │
│   └─ answer → save_assistant → extract_memory → update_memory│
│ Checkpoint: PostgreSQL（只存小状态，不存完整历史）            │
└───────────────┬──────────────────────────────┬─────────────┘
                │                              │
┌───────────────▼──────────────┐  ┌────────────▼─────────────┐
│ Context Manager（P2）         │  │ Memory Manager（P1）      │
│ Token 预算 / 滑动窗口         │  │ 抽取 / 分类 / 去重 / 冲突 │
│ L1/L2 结构化摘要 / Prompt 组装│  │ 检索 / CRUD / 过期 / 审计 │
└───────────────┬──────────────┘  └────────────┬─────────────┘
                │                              │
┌───────────────▼──────────────┐  ┌────────────▼─────────────┐
│ 数据访问层（repositories.py）│  │ 检索/写入同一层            │
│ 会话/消息/摘要/项目/来源/用量│  │ PostgreSQL + Qdrant       │
└───────────────┬──────────────┘  └────────────┬─────────────┘
                │                              │
        ┌───────▼────────┐            ┌────────▼───────┐
        │ PostgreSQL     │            │ Qdrant         │
        │ 唯一规范数据源 │            │ 可重建向量索引 │
        └────────────────┘            └────────────────┘

外部依赖：DeepSeek Messages/Responses/Chat Completions、SiliconFlow Embedding/Reranker、
SearXNG、trafilatura。`FastEmbedder` 仅为显式 opt-in 的本地回退。
```

## 2. 请求时序（一次对话）

1. `POST /chat` 校验 API Key 和限流。
2. 确保 `conversations` 行存在；插入 `messages(user)`。
3. `graph.ainvoke({user_id, conversation_id, project_id, user_input, user_message_id})`，
   `thread_id = conversation_id`。
4. `load_conversation`：补全项目绑定、首轮标题、清空上一轮临时字段。
5. `retrieve_memories`：向量 + 关键词混合检索，结果以小列表进入 State。
6. `plan`：读取最近 6 条消息（从 PostgreSQL，不放进 State）＋记忆提示，
   LLM 返回 `{needs_search, queries, reason}`；失败则关键词启发式。
7. `search`（可选）：SearXNG 并行搜索、去重、抓取；结果写入 `search_sources`，
   State 只保留 source ids 与 title/url 摘要。
8. `answer`：按 id 从 `search_sources` 取回正文；Context Manager 组装 Prompt；
   LLM 生成回答；追加“来源”链接。
9. `save_assistant`：写入 `messages(assistant)`（metadata 含模型、来源 id、上下文指标），
   把来源关联到 assistant 消息，释放 State 中的记忆正文。
10. `extract_memory`：LLM 从本轮用户/助手文本抽取候选（0–6 条）。
11. `update_memory`：嵌入、近邻、LLM 冲突判定、PostgreSQL 事务写入、Qdrant 同步、审计。
12. 返回 `ChatResponse`（回答、记忆计数、来源、上下文/压缩指标、消息 id）。

## 3. 状态与幂等

| 主题 | 设计 |
|---|---|
| 聊天历史 | 只存 PostgreSQL；LangGraph State 不保存消息列表 |
| Checkpoint | `thread_id=conversation_id`；服务重启后可恢复执行状态 |
| 用户消息 | 在进入 Graph 前写入，Graph 失败时用户消息仍保留，可重试 |
| 回答落库 | 由 `save_assistant` 节点完成，避免 API 与 Graph 重复写 |
| 压缩互斥 | PostgreSQL advisory lock（按 conversation） |
| 摘要提交 | 先写摘要版本，再 `UPDATE messages SET compacted=TRUE` |
| 向量写入 | `upsert` 幂等；删除/替代先从 Qdrant 删点 |
| 记忆精确去重 | `UNIQUE(user_id, content_hash)` + `ON CONFLICT` |
| 记忆冲突 | 新行 + 旧行 `superseded`（保留历史），`superseded_by` 指向新行 |
| 迁移 | 每个文件独立事务 + 校验和 + advisory lock |

## 4. 数据库 Schema 与兼容性

基线 `001_init.sql` 完全保留，002/003 只做增量：

| 表 | 关键字段 | 说明 |
|---|---|---|
| `conversations` | id(UUID), user_id, title, project_id*, metadata*, created_at, updated_at | *新增 |
| `messages` | id(BIGSERIAL), conversation_id, role, content, token_estimate, compacted, metadata, created_at | 原文永久保留 |
| `conversation_summaries` | level(1/2), version, content, structured*, covers_from/to, parent_summary_ids, source_message_ids*, is_active, token_estimate, 模型与用量* | 版本化，不覆盖 |
| `projects` | user_id+name 唯一, description, status, metadata | 项目状态 |
| `project_events` | project_id, event_type, description, content_hash 唯一, source_message_ids | 事件历史 |
| `memory_items` | kind, content, content_hash, confidence, importance, status, valid_from/until, superseded_by*, keywords*, is_pinned*, source_message_ids, source_conversation_id*, access_count*, metadata | 规范记忆 |
| `memory_events`* | memory_id, action, old/new content, reason, source_message_ids | 审计 |
| `search_sources` | conversation_id, message_id, title, url, snippet, fetched_text | 来源引用 |
| `model_usage` | model, purpose, provider*, input/output/cached tokens, latency_ms, cost_usd | 可观测性 |

\* 为 002/003 新增字段。

索引新增：`pg_trgm(content)`、`(user_id, project_id, kind, status)`、`(user_id, updated_at)`、
`superseded_by`、`source_conversation_id`、摘要覆盖区间、`(project_id, updated_at)`。

## 5. 上下文预算与压缩

```text
raw_context = MODEL_CONTEXT_TOKENS
output_reserve = min(MODEL_OUTPUT_TOKENS, raw_context / 3)
safety = max(512, raw_context × CONTEXT_SAFETY_BUFFER_RATIO)
input_budget = raw_context - output_reserve - safety
compress_at = input_budget × CONTEXT_SOFT_LIMIT_RATIO     # 0.72
warn_at     = input_budget × CONTEXT_WARN_RATIO           # 0.85
```

组装顺序：

1. 系统规则（含网页不可信声明）
2. 项目状态（可选）
3. L2 / L1 摘要
4. 相关长期记忆（受 `MEMORY_INJECT_TOKEN_BUDGET` 限制）
5. 外部检索证据（受 `SEARCH_INJECT_TOKEN_BUDGET` 限制）
6. 最近完整轮次（`RECENT_TURN_COUNT` 原文）
7. 当前问题（若数据库末尾不是它则追加）

超限处理顺序：压缩历史 → 裁剪最旧完整轮次 → 丢弃记忆注入 → 丢弃搜索证据 →
丢弃 L1 摘要 → 仍有问题则返回可操作的 422 错误。

## 6. 检索与排序

记忆混合分数（0–1）：

```text
score = clamp(0.68·cosine
            + 0.18·importance
            + 0.09·keyword_hit_ratio
            + 0.10·exact_substring
            + 0.05·is_pinned)
```

默认过滤：`status='active'`、未过期、`user_id` 匹配；可选项目、kind、时间。
按项目检索时同时命中该项目的记忆与全局记忆（`project_id IS NULL`），因此跨项目偏好不会丢失。
结果按 content 归一化后去重，最多 `MAX_MEMORY_ITEMS` 条进入 Prompt。

## 7. 外部服务与失败模式

| 依赖 | 失败时行为 |
|---|---|
| LLM 回答 | 抛错 → API 502；用户消息保留可重试 |
| LLM 规划 | 使用关键词启发式 |
| LLM 摘要 | 记录错误，不标记 compacted，本轮改用裁剪 |
| LLM 记忆抽取/冲突 | 跳过本轮记忆，回答仍成功 |
| Qdrant 查询 | 记录警告，退回关键词检索/空记忆 |
| Qdrant 写入 | 记忆写入失败（抽取节点捕获），回答不受影响 |
| SearXNG/抓取 | 搜索分支返回空来源，正常回答 |
| PostgreSQL | 启动/请求失败（核心依赖，无降级） |

## 8. 安全边界

- API Key 只来自环境变量；日志不输出 Key。
- 所有查询带 `user_id`（当前固定 `local`，为多用户预留）。
- 搜索 URL 校验 + 每跳重定向校验 + 内网/元数据地址拒绝 + 下载/正文大小限制。
- 网页与记忆内容在 Prompt 中标注为数据而非指令。
- 记忆删除同步删除向量；过期记忆归档并删除向量。

## 9. 扩展点

- `Embedder` / `Reranker` 协议：云端 OpenAI 兼容实现为默认，可替换为公司内部服务。
- `MemoryManager` 的抽取/冲突提示词：可替换为 Mem0/Graphiti 适配器，但保持单一规范源。
- `SummaryService`：可增加 L3、实体图谱或摘要校正任务。
- `UsageRecorder`：可接入 Prometheus/OpenTelemetry。

## 10. 2026-11 扩展架构（P4）

```text
Browser (official chat-demo fork)
  │  仅持有 API_ACCESS_TOKEN
  ▼
FastAPI /anthropic/v1/messages ──► 会话/消息镜像（PostgreSQL）
  │        │
  │        ├─ memory.search → system 注入
  │        ├─ X-Search-Mode:
  │        │    native → DeepSeek 原生工具直通
  │        │    custom → LangGraph/SearXNG → 证据注入 → 移除原生工具
  │        ▼
  │      DeepSeek Messages API（stream 原样透传）
  │        │ thinking/signature/server_tool_use/citations
  │        ▼
  └── SSE 原样返回浏览器；结束时持久化 blocks/thinking/usage/来源
```

关键决策：

1. **浏览器不接触上游 Key**：`app/security.py` 校验应用令牌，`app/official_chat.py` 注入上游 Key。
2. **协议不丢块**：`MessageStreamAccumulator` 保留 thinking、signature、server_tool_use、
   web_search/web_fetch 结果与 citations；`DeepSeekClient._merge_system()` 把
   `reasoning_content` 还原为 thinking 块，供工具多轮回传。
3. **两套搜索互斥**：native 只走 DeepSeek 服务端工具；custom 会删除原生工具并用自有
   SearXNG 结果替换，避免同一轮重复搜索。
4. **历史权威源**：`/ui/sessions` 把完整 chat-demo Session 写入
   `conversations.metadata.client_state`，同时按 `client_id` 幂等镜像到 `messages`；
   IndexedDB 只做缓存/离线回退。
5. **可恢复 SSE**：`stream_runs` + `stream_events` 保存 seq；`Last-Event-ID` 重放；
   客户端断开时把已生成部分落库为 `stopped`。
6. **压缩可恢复**：`compression_runs` 的 `(conversation_id, idempotency_key)` 唯一；
   completed 的 chunk 不重复摘要；`memory_item_versions` 保留记忆历史。
7. **Token 校准**：`TokenCounter.observe()` 用真实 usage 校正估算；
   `model_usage.estimation_ratio` 与摘要 `actual/estimated_input_tokens` 可审计。
8. **云端 Embedding**：`OpenAIEmbedder` 调用 `POST {base}/embeddings`；
   启动不下载模型；`BGEAPIReranker` 调用 `/rerank`，失败回退混合分。

新增数据表/列见 `sql/004_official_chat.sql`（完全增量，不修改 001–003）。
