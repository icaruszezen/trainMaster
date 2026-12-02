-- 0024_ai_pipeline_templates: visual node-based AI pipeline templates (AI 流水线模板)
-- and traceability links from prelabel_jobs back to the source pipeline template.

CREATE TABLE ai_pipeline_templates (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name                text NOT NULL,
    description         text NOT NULL DEFAULT '',
    category            text NOT NULL DEFAULT 'custom' CHECK (category IN ('local', 'vlm', 'dag', 'custom')),
    tags                text[] NOT NULL DEFAULT '{}',
    graph               jsonb NOT NULL DEFAULT '{"version":1,"nodes":[],"edges":[]}',
    is_builtin          boolean NOT NULL DEFAULT false,
    builtin_key         text,
    builtin_order       integer NOT NULL DEFAULT 0,
    node_count          integer NOT NULL DEFAULT 0 CHECK (node_count >= 0),
    is_valid            boolean NOT NULL DEFAULT false,
    prelabel_compatible boolean NOT NULL DEFAULT false,
    model_keys          text[] NOT NULL DEFAULT '{}',
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ai_pipeline_templates_builtin_key_check CHECK (
        (is_builtin AND builtin_key IS NOT NULL AND btrim(builtin_key) <> '')
        OR (NOT is_builtin AND builtin_key IS NULL)
    )
);

CREATE UNIQUE INDEX ai_pipeline_templates_name_key
    ON ai_pipeline_templates (lower(name));

CREATE UNIQUE INDEX ai_pipeline_templates_builtin_key_idx
    ON ai_pipeline_templates (builtin_key)
    WHERE builtin_key IS NOT NULL;

CREATE INDEX ai_pipeline_templates_order_idx
    ON ai_pipeline_templates (is_builtin ASC, builtin_order ASC, updated_at DESC, id DESC);

ALTER TABLE prelabel_jobs
    ADD COLUMN pipeline_template_id   bigint REFERENCES ai_pipeline_templates (id) ON DELETE SET NULL,
    ADD COLUMN pipeline_template_name text NOT NULL DEFAULT '';

CREATE INDEX prelabel_jobs_pipeline_template_idx
    ON prelabel_jobs (pipeline_template_id)
    WHERE pipeline_template_id IS NOT NULL;
