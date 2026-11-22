# API 使用示例

所有接口（除 `/health`）都需要：

```bash
-H "X-API-Key: ${API_ACCESS_TOKEN}"
```

先加载环境变量：

```bash
set -a; . ./.env; set +a
BASE="http://localhost"          # 生产环境换成 https://${DOMAIN}
AUTH="X-API-Key: ${API_ACCESS_TOKEN}"
```

## 1. 健康检查

```bash
curl -sS "${BASE}/health"
# {"status":"ok","model":"deepseek-flash","version":"0.2.0"}

curl -sS "${BASE}/health/ready"
# {"database":true,"qdrant":true,"model":"deepseek-flash"}
```

## 2. 对话

```bash
curl -sS "${BASE}/chat" \
  -H "Content-Type: application/json" \
  -H "${AUTH}" \
  -d '{"message":"帮我设计一个 Python AI Agent 的长期记忆结构"}'
```

响应（节选）：

```json
{
  "conversation_id": "0f2f...",
  "answer": "...",
  "memories_saved": 2,
  "memories_updated": 0,
  "memories_superseded": 0,
  "search_sources": [],
  "estimated_context_tokens": 1834,
  "input_budget": 113664,
  "context": {
    "estimated_tokens": 1834,
    "input_budget": 113664,
    "trigger_tokens": 81838,
    "warning": false,
    "breakdown": {"system": 420, "summaries": 0, "memories": 260, "sources": 0, "history": 1154, "dropped_turns": 0},
    "compression": {"triggered": false, "compressed_messages": 0, "after_tokens": 0, "levels": []}
  },
  "user_message_id": 1,
  "assistant_message_id": 2
}
```

继续同一个会话：

```bash
curl -sS "${BASE}/chat" \
  -H "Content-Type: application/json" \
  -H "${AUTH}" \
  -d '{"conversation_id":"0f2f...","message":"我们刚才确定了哪些技术决策？"}'
```

绑定项目（可选）：

```bash
curl -sS "${BASE}/chat" \
  -H "Content-Type: application/json" \
  -H "${AUTH}" \
  -d '{"project_id":"<project-uuid>","message":"记录一下这个项目的下一步计划"}'
```

## 3. 会话与历史

```bash
curl -sS "${BASE}/conversations" -H "${AUTH}"
curl -sS "${BASE}/conversations/<conversation-uuid>" -H "${AUTH}"
curl -sS "${BASE}/conversations/<conversation-uuid>/messages?limit=50" -H "${AUTH}"
curl -sS "${BASE}/conversations/<conversation-uuid>/summaries" -H "${AUTH}"
curl -sS "${BASE}/conversations/<conversation-uuid>/sources" -H "${AUTH}"

# 基于原始消息重新校正摘要（下一轮对话会重建 L1/L2）
curl -sS -X POST "${BASE}/conversations/<conversation-uuid>/resummarize" -H "${AUTH}"

curl -sS -X PATCH "${BASE}/conversations/<conversation-uuid>" \
  -H "Content-Type: application/json" -H "${AUTH}" \
  -d '{"title":"长期记忆设计讨论"}'
```

## 4. 记忆

### 检索

```bash
curl -G "${BASE}/memories/search" -H "${AUTH}" \
  --data-urlencode "query=数据库和向量存储选型" \
  --data-urlencode "limit=10"
```

可选过滤：`project_id`、`kind`（fact/event/project_state/preference/procedure）。

### 列表

```bash
curl -G "${BASE}/memories" -H "${AUTH}" \
  --data-urlencode "status=active" \
  --data-urlencode "kind=fact" \
  --data-urlencode "q=PostgreSQL" \
  --data-urlencode "limit=20" \
  --data-urlencode "offset=0"
```

### 手动新增

```bash
curl -sS -X POST "${BASE}/memories" \
  -H "Content-Type: application/json" -H "${AUTH}" \
  -d '{
    "content":"用户偏好使用开源工具",
    "kind":"preference",
    "importance":0.8,
    "confidence":1.0,
    "project_name":"Personal Agent",
    "keywords":["开源","偏好"]
  }'
```

### 查看来源与审计

```bash
curl -sS "${BASE}/memories/<memory-uuid>" -H "${AUTH}"
```

返回 `sources`（原始消息）与 `events`（created/merged/updated/superseded/...）。

### 修改

```bash
curl -sS -X PATCH "${BASE}/memories/<memory-uuid>" \
  -H "Content-Type: application/json" -H "${AUTH}" \
  -d '{"content":"用户偏好开源工具，数据库使用 PostgreSQL 17","importance":0.9}'
```

修改会重新计算内容哈希并重新嵌入；与已有记忆冲突时返回 409。

### 删除 / 归档

```bash
curl -sS -X DELETE "${BASE}/memories/<memory-uuid>" -H "${AUTH}"
curl -sS -X POST "${BASE}/memories/<memory-uuid>/archive" -H "${AUTH}"
```

### 导出 / 过期清理 / 重建索引

```bash
curl -sS "${BASE}/memories/export" -H "${AUTH}" > memories.json
curl -sS -X POST "${BASE}/memories/expire" -H "${AUTH}"
curl -sS -X POST "${BASE}/memories/reindex" \
  -H "Content-Type: application/json" -H "${AUTH}" \
  -d '{"recreate": true}'
```

## 5. 项目与用量

```bash
curl -sS "${BASE}/projects" -H "${AUTH}"
curl -sS "${BASE}/projects/<project-uuid>" -H "${AUTH}"

curl -G "${BASE}/usage" -H "${AUTH}" \
  --data-urlencode "conversation_id=<conversation-uuid>" \
  --data-urlencode "limit=100"
```

## 6. 错误码

| 状态码 | 含义 |
|---|---|
| 401 | API Key 缺失/错误 |
| 404 | 会话/记忆/项目不存在 |
| 409 | 修改记忆导致内容哈希冲突 |
| 422 | 输入超出上下文预算（可缩短问题或提高 `MODEL_CONTEXT_TOKENS`） |
| 429 | 超过 `API_RATE_LIMIT_PER_MINUTE` |
| 502 | Agent/LLM 执行失败（用户消息已保留，可重试） |
| 503 | `/health/ready` 依赖未就绪 |
