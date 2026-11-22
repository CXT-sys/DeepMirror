-- 002: long-term memory enhancements (P1).
-- Safe to re-run: every statement is idempotent. Existing rows keep their data.
-- PostgreSQL remains the single source of truth; Qdrant is rebuilt from it.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Provenance and lifecycle -------------------------------------------------
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS superseded_by UUID REFERENCES memory_items(id) ON DELETE SET NULL;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS source_conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS access_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS last_accessed_at TIMESTAMPTZ;
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS embedding_model TEXT NOT NULL DEFAULT '';
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS keywords TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
ALTER TABLE memory_items
    ADD COLUMN IF NOT EXISTS is_pinned BOOLEAN NOT NULL DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_memory_user_project_kind
    ON memory_items(user_id, project_id, kind, status);
CREATE INDEX IF NOT EXISTS idx_memory_content_trgm
    ON memory_items USING gin (content gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_memory_updated
    ON memory_items(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_memory_superseded_by
    ON memory_items(superseded_by)
    WHERE superseded_by IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_memory_conversation
    ON memory_items(source_conversation_id);

-- Audit trail: every create/update/supersede/archive/delete keeps a record.
CREATE TABLE IF NOT EXISTS memory_events (
    id BIGSERIAL PRIMARY KEY,
    memory_id UUID REFERENCES memory_items(id) ON DELETE SET NULL,
    user_id TEXT NOT NULL DEFAULT 'local',
    action TEXT NOT NULL CHECK (action IN (
        'created', 'updated', 'merged', 'superseded', 'archived', 'deleted', 'restored'
    )),
    old_content TEXT,
    new_content TEXT,
    reason TEXT NOT NULL DEFAULT '',
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    source_message_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[],
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_memory_events_memory
    ON memory_events(memory_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memory_events_user
    ON memory_events(user_id, created_at DESC);
