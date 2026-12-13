-- Migration 001: Anonymous Customer Ordering Behaviour Event Storage
-- Stores touch and voice ordering sequences, category/product views, cart mutations,
-- checkout transitions, and order completions/abandonments without personal data.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS customer_behavior_events (
    event_id UUID PRIMARY KEY,
    session_id TEXT NOT NULL,
    order_id TEXT NULL,
    event_type TEXT NOT NULL,
    item_id TEXT NULL,
    item_name TEXT NULL,
    category_id TEXT NULL,
    category_name TEXT NULL,
    subcategory_id TEXT NULL,
    subcategory_name TEXT NULL,
    quantity INTEGER NULL,
    sequence_index INTEGER NOT NULL,
    channel TEXT NOT NULL CHECK (channel IN ('touch', 'voice', 'system')),
    "timestamp" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    daypart TEXT NOT NULL,
    success BOOLEAN NOT NULL DEFAULT TRUE,
    current_page TEXT NULL,
    destination_page TEXT NULL,
    idempotency_key TEXT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_cbe_session_seq
    ON customer_behavior_events (session_id, sequence_index);

CREATE INDEX IF NOT EXISTS idx_cbe_timestamp
    ON customer_behavior_events ("timestamp" DESC);

CREATE INDEX IF NOT EXISTS idx_cbe_item_id
    ON customer_behavior_events (item_id)
    WHERE item_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_cbe_event_type
    ON customer_behavior_events (event_type, "timestamp" DESC);

CREATE INDEX IF NOT EXISTS idx_cbe_category_sub
    ON customer_behavior_events (category_id, subcategory_id);

CREATE INDEX IF NOT EXISTS idx_cbe_order_id
    ON customer_behavior_events (order_id)
    WHERE order_id IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_cbe_idempotency_key
    ON customer_behavior_events (idempotency_key)
    WHERE idempotency_key IS NOT NULL;

INSERT INTO schema_migrations (version, name)
VALUES (1, '001_customer_behavior_events')
ON CONFLICT (version) DO NOTHING;
