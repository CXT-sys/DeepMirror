CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'local',
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
    ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    compacted BOOLEAN NOT NULL DEFAULT FALSE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id
    ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_uncompacted
    ON messages(conversation_id, compacted, id);

-- Active level-1 summary represents the most recently compacted section.
-- Active level-2 summary represents older level-1 summaries rolled up together.
-- Rows are versioned; never overwrite the only copy of a prior summary.
CREATE TABLE IF NOT EXISTS conversation_summaries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    level SMALLINT NOT NULL CHECK (level IN (1, 2)),
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    covers_from_message_id BIGINT,
    covers_to_message_id BIGINT,
    parent_summary_ids UUID[] NOT NULL DEFAULT ARRAY[]::UUID[],
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(conversation_id, level, version)
);
CREATE INDEX IF NOT EXISTS idx_summaries_active
    ON conversation_summaries(conversation_id, level, is_active, created_at DESC);

CREATE TABLE IF NOT EXISTS projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(user_id, name)
);

CREATE TABLE IF NOT EXISTS project_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'local',
    event_type TEXT NOT NULL,
    description TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_message_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[],
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE(project_id, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_project_events_project_time
    ON project_events(project_id, occurred_at DESC);

-- PostgreSQL is the source of truth for memories. Qdrant stores only the
-- embedding + memory_id payload and can be rebuilt from this table.
CREATE TABLE IF NOT EXISTS memory_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL DEFAULT 'local',
    project_id UUID REFERENCES projects(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('fact', 'event', 'project_state', 'preference', 'procedure')),
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.75 CHECK (confidence >= 0 AND confidence <= 1),
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance >= 0 AND importance <= 1),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'archived', 'deleted')),
    valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_until TIMESTAMPTZ,
    source_message_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[],
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(user_id, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_memory_user_status
    ON memory_items(user_id, status, importance DESC);
CREATE INDEX IF NOT EXISTS idx_memory_project
    ON memory_items(project_id, status);
CREATE INDEX IF NOT EXISTS idx_memory_expiry
    ON memory_items(user_id, valid_until)
    WHERE status='active' AND valid_until IS NOT NULL;

CREATE TABLE IF NOT EXISTS search_sources (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    snippet TEXT NOT NULL DEFAULT '',
    fetched_text TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_search_sources_conversation
    ON search_sources(conversation_id, created_at DESC);

CREATE TABLE IF NOT EXISTS model_usage (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    model TEXT NOT NULL,
    purpose TEXT NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    estimated_input_tokens INTEGER,
    latency_ms INTEGER,
    cost_usd NUMERIC(14, 8),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_model_usage_created ON model_usage(created_at DESC);

-- LangGraph's Postgres checkpointer creates and owns its checkpoint tables
-- via AsyncPostgresSaver.setup(); do not create those tables manually here.
