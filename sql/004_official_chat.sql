-- 004: official chat-demo integration, memory provenance v2, resumable streams
-- and compression-run bookkeeping.
--
-- Additive and idempotent: no existing column is dropped or rewritten, and all
-- original messages remain in ``messages``. PostgreSQL stays authoritative;
-- Qdrant remains a rebuildable index.

-- ---------------------------------------------------------------------------
-- Memory provenance / timeline / quality / versioning
-- ---------------------------------------------------------------------------
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS source_quotes JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS source_roles TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS event_time TIMESTAMPTZ;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS supersedes_id UUID REFERENCES memory_items(id) ON DELETE SET NULL;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS project_phase TEXT NOT NULL DEFAULT '';
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS quality_score REAL;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS quality_notes JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS last_verified_at TIMESTAMPTZ;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS extraction_model TEXT NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS idx_memory_event_time
    ON memory_items(user_id, event_time DESC)
    WHERE event_time IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_memory_phase
    ON memory_items(user_id, project_id, project_phase, status);
CREATE INDEX IF NOT EXISTS idx_memory_quality
    ON memory_items(user_id, quality_score DESC);

-- Append-only snapshots. ``memory_items`` keeps the current row; this table
-- keeps every state so a supersede/merge never destroys history.
CREATE TABLE IF NOT EXISTS memory_item_versions (
    id BIGSERIAL PRIMARY KEY,
    memory_id UUID NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'local',
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    kind TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.75,
    status TEXT NOT NULL,
    project_id UUID REFERENCES projects(id) ON DELETE SET NULL,
    project_phase TEXT NOT NULL DEFAULT '',
    source_message_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[],
    source_quotes JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_roles TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    quality_score REAL,
    quality_notes JSONB NOT NULL DEFAULT '{}'::jsonb,
    event_time TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    changed_by TEXT NOT NULL DEFAULT 'system',
    change_reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(memory_id, version)
);
CREATE INDEX IF NOT EXISTS idx_memory_versions_memory
    ON memory_item_versions(memory_id, version DESC);

ALTER TABLE projects
    ADD COLUMN IF NOT EXISTS phase TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_projects_phase ON projects(user_id, phase);

-- ---------------------------------------------------------------------------
-- UI session mirror: conversations.metadata.client_state is the canonical
-- chat-demo session (branches, blocks, files). Messages are mirrored for
-- memory provenance and agent context, keyed by the browser message id.
-- ---------------------------------------------------------------------------
ALTER TABLE messages ADD COLUMN IF NOT EXISTS client_id TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS client_parent_id TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS selected_child_id TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'done';
ALTER TABLE messages ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_client_id
    ON messages(conversation_id, client_id)
    WHERE client_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_messages_status
    ON messages(conversation_id, status);
CREATE INDEX IF NOT EXISTS idx_conversations_metadata
    ON conversations USING gin (metadata jsonb_path_ops);

-- Uploaded Files API objects are tracked so deletion can be audited and the
-- browser never needs to know the upstream key.
CREATE TABLE IF NOT EXISTS uploaded_files (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL DEFAULT 'local',
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    file_id TEXT NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL DEFAULT '',
    size_bytes BIGINT NOT NULL DEFAULT 0,
    purpose TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at TIMESTAMPTZ,
    UNIQUE(user_id, file_id)
);
CREATE INDEX IF NOT EXISTS idx_uploaded_files_conversation
    ON uploaded_files(conversation_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- Resumable SSE runs: events are append-only; a client can reconnect with
-- Last-Event-ID and replay. Old runs are pruned by the application.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS stream_runs (
    id UUID PRIMARY KEY,
    conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'local',
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'stopped', 'error')),
    mode TEXT NOT NULL DEFAULT 'custom',
    request JSONB NOT NULL DEFAULT '{}'::jsonb,
    answer TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_seq INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_stream_runs_conversation
    ON stream_runs(conversation_id, created_at DESC);

CREATE TABLE IF NOT EXISTS stream_events (
    run_id UUID NOT NULL REFERENCES stream_runs(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    event TEXT NOT NULL,
    data JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, seq)
);

-- ---------------------------------------------------------------------------
-- Compression runs: idempotent units of work. A crashed run is resumed by the
-- next build_context call; a completed chunk is never summarized twice.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS compression_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'failed', 'interrupted')),
    level SMALLINT NOT NULL DEFAULT 1,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    from_message_id BIGINT,
    to_message_id BIGINT,
    idempotency_key TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 1,
    report JSONB NOT NULL DEFAULT '{}'::jsonb,
    error TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(conversation_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_compression_runs_conversation
    ON compression_runs(conversation_id, status, updated_at DESC);

ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS actual_input_tokens INTEGER;
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS estimated_input_tokens INTEGER;
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS compression_status TEXT NOT NULL DEFAULT 'complete';
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS covered_turn_count INTEGER NOT NULL DEFAULT 0;

ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS estimation_ratio REAL;
ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS protocol TEXT NOT NULL DEFAULT '';
ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS provider_request_id TEXT;
ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS reasoning_tokens INTEGER;
