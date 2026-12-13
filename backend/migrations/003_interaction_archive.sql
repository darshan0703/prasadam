-- Migration 003: Canonical Customer Interaction Archive
-- Stores complete, multi-turn customer interaction trajectories for:
--   - Exact session reconstruction
--   - Cashier accuracy & reliability evaluation
--   - LLM, tool-calling, POS, voice & navigation diagnostics
--   - Multi-turn SFT, evaluation & preference dataset generation
--
-- Raw archive tables are strictly separated from derived datasets/labels.
-- No customer PII (names, phone numbers, emails, payment credentials) or
-- hidden chain-of-thought is intentionally stored.

CREATE TABLE IF NOT EXISTS interaction_sessions (
    session_id TEXT PRIMARY KEY,
    kiosk_id TEXT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (
        status IN ('active', 'completed', 'abandoned', 'cancelled', 'timed_out', 'interrupted', 'error', 'incomplete')
    ),
    channel TEXT NOT NULL DEFAULT 'touch' CHECK (
        channel IN ('touch', 'voice', 'mixed')
    ),
    primary_language TEXT NULL,
    detected_languages JSONB NOT NULL DEFAULT '[]'::jsonb,
    app_version TEXT NULL,
    provider TEXT NULL,
    model TEXT NULL,
    adapter_id TEXT NULL,
    recording_eligible BOOLEAN NOT NULL DEFAULT TRUE,
    consent_status TEXT NOT NULL DEFAULT 'eligible' CHECK (
        consent_status IN ('eligible', 'disabled', 'opted_out', 'test_mode')
    ),
    outcome TEXT NULL CHECK (
        outcome IS NULL OR outcome IN ('completed', 'abandoned', 'cancelled', 'timed_out', 'interrupted', 'error', 'incomplete')
    ),
    abandonment_reason TEXT NULL,
    order_id TEXT NULL,
    order_completed BOOLEAN NOT NULL DEFAULT FALSE,
    completeness_status TEXT NOT NULL DEFAULT 'recording' CHECK (
        completeness_status IN ('recording', 'complete', 'partial', 'degraded_outage')
    ),
    capture_failures_count INTEGER NOT NULL DEFAULT 0,
    last_successful_event_id UUID NULL,
    last_successful_event_at TIMESTAMPTZ NULL,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_is_started_at
    ON interaction_sessions (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_is_status_outcome
    ON interaction_sessions (status, outcome, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_is_order_id
    ON interaction_sessions (order_id)
    WHERE order_id IS NOT NULL;


CREATE TABLE IF NOT EXISTS interaction_events (
    event_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    turn_id TEXT NULL,
    sequence_number INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    "timestamp" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_component TEXT NOT NULL,
    interaction_id TEXT NULL,
    parent_event_id UUID NULL,
    channel TEXT NOT NULL DEFAULT 'touch' CHECK (
        channel IN ('touch', 'voice', 'mixed', 'system')
    ),
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    recording_status TEXT NOT NULL DEFAULT 'recorded' CHECK (
        recording_status IN ('recorded', 'redacted', 'partial', 'failed')
    ),
    idempotency_key TEXT NULL,
    UNIQUE (session_id, sequence_number)
);

CREATE INDEX IF NOT EXISTS idx_ie_session_seq
    ON interaction_events (session_id, sequence_number);

CREATE INDEX IF NOT EXISTS idx_ie_turn_id
    ON interaction_events (turn_id)
    WHERE turn_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_ie_event_type
    ON interaction_events (event_type, "timestamp" DESC);

CREATE UNIQUE INDEX IF NOT EXISTS uq_ie_idempotency_key
    ON interaction_events (idempotency_key)
    WHERE idempotency_key IS NOT NULL;


CREATE TABLE IF NOT EXISTS model_invocations (
    invocation_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    turn_id TEXT NULL,
    interaction_id TEXT NULL,
    round_index INTEGER NOT NULL DEFAULT 0,
    invocation_order INTEGER NOT NULL DEFAULT 0,
    provider TEXT NULL,
    model TEXT NULL,
    adapter_id TEXT NULL,
    adapter_version TEXT NULL,
    prompt_variant TEXT NULL,
    prompt_version TEXT NULL,
    generation_settings JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ NULL,
    duration_ms DOUBLE PRECISION NULL,
    ttft_ms DOUBLE PRECISION NULL,
    input_tokens INTEGER NULL,
    cached_tokens INTEGER NULL,
    output_tokens INTEGER NULL,
    total_tokens INTEGER NULL,
    finish_reason TEXT NULL,
    system_prompt TEXT NULL,
    request_messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    available_tools JSONB NOT NULL DEFAULT '[]'::jsonb,
    kiosk_context JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_response JSONB NULL,
    parsed_response JSONB NOT NULL DEFAULT '{}'::jsonb,
    parse_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    retry_info JSONB NOT NULL DEFAULT '{}'::jsonb,
    ok BOOLEAN NOT NULL DEFAULT TRUE,
    error_detail TEXT NULL,
    idempotency_key TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_mi_session_turn
    ON model_invocations (session_id, turn_id, invocation_order);

CREATE UNIQUE INDEX IF NOT EXISTS uq_mi_idempotency_key
    ON model_invocations (idempotency_key)
    WHERE idempotency_key IS NOT NULL;


CREATE TABLE IF NOT EXISTS tool_executions (
    tool_execution_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    turn_id TEXT NULL,
    invocation_id UUID NULL REFERENCES model_invocations(invocation_id) ON DELETE SET NULL,
    execution_order INTEGER NOT NULL DEFAULT 0,
    tool_call_id TEXT NULL,
    tool_name TEXT NOT NULL,
    raw_arguments TEXT NULL,
    model_arguments JSONB NULL,
    validated_arguments JSONB NULL,
    validation_outcome TEXT NOT NULL DEFAULT 'pending' CHECK (
        validation_outcome IN ('pending', 'valid', 'malformed_json', 'schema_rejected', 'disallowed_tool', 'budget_exceeded', 'unknown_tool')
    ),
    validation_error TEXT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ NULL,
    duration_ms DOUBLE PRECISION NULL,
    status TEXT NOT NULL CHECK (
        status IN ('success', 'partial_success', 'failure', 'rejected', 'timeout', 'cancelled', 'skipped_duplicate')
    ),
    result JSONB NULL,
    error_detail TEXT NULL,
    retry_info JSONB NOT NULL DEFAULT '{}'::jsonb,
    returned_to_model BOOLEAN NOT NULL DEFAULT FALSE,
    returned_payload JSONB NULL,
    idempotency_key TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_te_session_turn
    ON tool_executions (session_id, turn_id, execution_order);

CREATE INDEX IF NOT EXISTS idx_te_invocation
    ON tool_executions (invocation_id)
    WHERE invocation_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_te_status
    ON tool_executions (status, tool_name);

CREATE UNIQUE INDEX IF NOT EXISTS uq_te_idempotency_key
    ON tool_executions (idempotency_key)
    WHERE idempotency_key IS NOT NULL;


CREATE TABLE IF NOT EXISTS pos_state_snapshots (
    snapshot_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    turn_id TEXT NULL,
    event_id UUID NULL,
    tool_execution_id UUID NULL,
    boundary TEXT NOT NULL CHECK (
        boundary IN ('turn_start', 'pre_mutation', 'post_mutation', 'turn_end', 'checkout', 'touch_cart')
    ),
    cart_before JSONB NULL,
    mutation_requested JSONB NULL,
    mutation_committed JSONB NULL,
    cart_after JSONB NOT NULL DEFAULT '[]'::jsonb,
    item_count INTEGER NOT NULL DEFAULT 0,
    cart_total NUMERIC(10, 2) NOT NULL DEFAULT 0.00,
    order_id TEXT NULL,
    checkout_outcome TEXT NULL,
    success BOOLEAN NOT NULL DEFAULT TRUE,
    partial_success BOOLEAN NOT NULL DEFAULT FALSE,
    error_detail TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    idempotency_key TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_pss_session_created
    ON pos_state_snapshots (session_id, created_at);

CREATE UNIQUE INDEX IF NOT EXISTS uq_pss_idempotency_key
    ON pos_state_snapshots (idempotency_key)
    WHERE idempotency_key IS NOT NULL;


CREATE TABLE IF NOT EXISTS assistant_responses (
    response_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    turn_id TEXT NULL,
    invocation_id UUID NULL REFERENCES model_invocations(invocation_id) ON DELETE SET NULL,
    text TEXT NOT NULL,
    language TEXT NULL,
    tool_execution_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_to_frontend BOOLEAN NOT NULL DEFAULT FALSE,
    delivered_at TIMESTAMPTZ NULL,
    tts_status TEXT NULL CHECK (
        tts_status IS NULL OR tts_status IN ('not_requested', 'synthesizing', 'synthesized', 'playback_started', 'playback_completed', 'failed', 'interrupted')
    ),
    tts_provider TEXT NULL,
    tts_voice TEXT NULL,
    tts_latency_ms DOUBLE PRECISION NULL,
    interrupted BOOLEAN NOT NULL DEFAULT FALSE,
    cancelled BOOLEAN NOT NULL DEFAULT FALSE,
    idempotency_key TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_ar_session_turn
    ON assistant_responses (session_id, turn_id, generated_at);

CREATE UNIQUE INDEX IF NOT EXISTS uq_ar_idempotency_key
    ON assistant_responses (idempotency_key)
    WHERE idempotency_key IS NOT NULL;


CREATE TABLE IF NOT EXISTS archive_audit_log (
    audit_id UUID PRIMARY KEY,
    action TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'system',
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_aal_created_at
    ON archive_audit_log (created_at DESC);


INSERT INTO schema_migrations (version, name)
VALUES (3, '003_interaction_archive')
ON CONFLICT (version) DO NOTHING;
