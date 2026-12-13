-- Prasadam Menu Catalogue & Structured Ingredient Foundation Schema
-- Idempotent migration for persisting the authoritative menu catalogue and tri-state ingredient records.

CREATE TABLE IF NOT EXISTS menu_sections (
    section_id TEXT PRIMARY KEY,
    category_id TEXT NOT NULL,
    group_letter TEXT,
    title_english TEXT NOT NULL,
    title_kannada TEXT,
    canonical_name TEXT NOT NULL,
    kannada_name TEXT,
    menu_order INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS menu_items (
    item_id TEXT PRIMARY KEY,
    section_id TEXT NOT NULL REFERENCES menu_sections(section_id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    kannada_name TEXT,
    price NUMERIC(10, 2) NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    image TEXT NOT NULL DEFAULT '',
    is_veg BOOLEAN NOT NULL DEFAULT TRUE,
    available BOOLEAN NOT NULL DEFAULT TRUE,
    requires_review BOOLEAN NOT NULL DEFAULT FALSE,
    review_reason TEXT,
    menu_order INTEGER NOT NULL DEFAULT 0,
    knowledge_basis TEXT NOT NULL DEFAULT 'public_culinary_reference',
    kitchen_verified BOOLEAN NOT NULL DEFAULT FALSE,
    absence_guarantee BOOLEAN NOT NULL DEFAULT FALSE,
    common_ingredients JSONB NOT NULL DEFAULT '[]'::jsonb,
    product_knowledge JSONB NOT NULL DEFAULT '{}'::jsonb,
    structured_ingredients JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_item JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS menu_item_ingredients (
    item_id TEXT NOT NULL REFERENCES menu_items(item_id) ON DELETE CASCADE,
    canonical_ingredient_id TEXT NOT NULL,
    canonical_label TEXT NOT NULL,
    presence_status TEXT NOT NULL CHECK (
        presence_status IN ('core', 'optional_or_variable', 'description_mention', 'explicitly_absent')
    ),
    hedged BOOLEAN NOT NULL DEFAULT FALSE,
    in_name BOOLEAN NOT NULL DEFAULT FALSE,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_mentions JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (item_id, canonical_ingredient_id)
);

CREATE INDEX IF NOT EXISTS idx_menu_sections_category
    ON menu_sections (category_id, menu_order);

CREATE INDEX IF NOT EXISTS idx_menu_items_section_avail
    ON menu_items (section_id, available, requires_review, menu_order);

CREATE INDEX IF NOT EXISTS idx_menu_items_structured_gin
    ON menu_items USING GIN (structured_ingredients);

CREATE INDEX IF NOT EXISTS idx_menu_item_ingredients_lookup
    ON menu_item_ingredients (canonical_ingredient_id, presence_status, item_id);

INSERT INTO schema_migrations (version, name)
VALUES (2, 'menu_catalogue_and_ingredients')
ON CONFLICT (version) DO NOTHING;
