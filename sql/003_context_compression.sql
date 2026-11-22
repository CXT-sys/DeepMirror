-- 003: multi-level, structured context compression (P2).
-- Safe to re-run. Original messages are never deleted by compression.

ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS structured JSONB;
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS source_message_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[];
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS model TEXT NOT NULL DEFAULT '';
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS input_tokens INTEGER;
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS output_tokens INTEGER;
ALTER TABLE conversation_summaries
    ADD COLUMN IF NOT EXISTS compression_run_id UUID;

CREATE INDEX IF NOT EXISTS idx_summaries_coverage
    ON conversation_summaries(conversation_id, covers_from_message_id, covers_to_message_id);

-- A conversation may optionally be bound to a long-lived project.
ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS project_id UUID REFERENCES projects(id) ON DELETE SET NULL;
ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;
CREATE INDEX IF NOT EXISTS idx_conversations_project
    ON conversations(project_id, updated_at DESC);

-- Token/cost telemetry extensions used by the LLM client.
ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS cached_input_tokens INTEGER;
ALTER TABLE model_usage
    ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT '';
