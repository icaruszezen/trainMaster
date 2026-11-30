-- 0022_prelabel: intelligent pre-annotation (智能预标注) and review source integration.
--
-- Supports all 6 models from AutoLabel (DINOv2, GroundingDINO, SAM 3, VLM review,
-- LocateAnything-3B, Anomalib):
--   - Reusable VLM API presets (OpenAI-compatible & Anthropic), executed from the Go server
--   - Batch pre-annotation jobs with single-model or multi-step pipelines, OK positive sample
--     selection, optional project binding, step-by-step intermediate results, and automatic
--     creation of a ready model review task (reviews) with AI rationale metadata
--   - Standalone single-model invocations (API + interactive playground)
--   - Weight file uploads and online download jobs
--   - Per-node prelabel capability snapshots reported by training nodes

CREATE TABLE prelabel_vlm_presets (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name            text NOT NULL,
    protocol        text NOT NULL DEFAULT 'openai' CHECK (protocol IN ('openai', 'anthropic')),
    api_base        text NOT NULL,
    api_key         text NOT NULL DEFAULT '',
    model           text NOT NULL,
    default_votes   integer NOT NULL DEFAULT 2 CHECK (default_votes BETWEEN 1 AND 5),
    timeout_seconds integer NOT NULL DEFAULT 60 CHECK (timeout_seconds BETWEEN 5 AND 600),
    is_default      boolean NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX prelabel_vlm_presets_name_key ON prelabel_vlm_presets (lower(name));

CREATE TABLE prelabel_jobs (
    id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name                 text NOT NULL,
    description          text NOT NULL DEFAULT '',
    project_id           bigint REFERENCES projects (id) ON DELETE SET NULL,
    preset_key           text NOT NULL DEFAULT 'custom',
    input_box_source     jsonb NOT NULL DEFAULT '{"kind":"none"}',
    pipeline             jsonb NOT NULL DEFAULT '[]',
    reference_dataset_id bigint REFERENCES datasets (id) ON DELETE SET NULL,
    reference_image_id   bigint REFERENCES dataset_images (id) ON DELETE SET NULL,
    status               text NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'canceled')),
    current_step_index   integer NOT NULL DEFAULT 0 CHECK (current_step_index >= 0),
    stage                text NOT NULL DEFAULT '',
    progress_done        integer NOT NULL DEFAULT 0,
    progress_total       integer NOT NULL DEFAULT 0,
    node_id              bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    attempts             integer NOT NULL DEFAULT 0,
    lease_expires_at     timestamptz,
    error                text NOT NULL DEFAULT '',
    error_detail         text NOT NULL DEFAULT '',
    summary              jsonb NOT NULL DEFAULT '{}',
    generated_review_id  bigint REFERENCES reviews (id) ON DELETE SET NULL,
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now(),
    started_at           timestamptz,
    finished_at          timestamptz
);
CREATE INDEX prelabel_jobs_status_idx ON prelabel_jobs (status, id);
CREATE INDEX prelabel_jobs_project_idx ON prelabel_jobs (project_id);

CREATE TABLE prelabel_job_datasets (
    job_id       bigint NOT NULL REFERENCES prelabel_jobs (id) ON DELETE CASCADE,
    dataset_id   bigint NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    position     integer NOT NULL CHECK (position >= 0),
    dataset_name text NOT NULL,
    ok_all       boolean NOT NULL DEFAULT false,
    PRIMARY KEY (job_id, dataset_id),
    UNIQUE (job_id, position)
);
CREATE INDEX prelabel_job_datasets_dataset_idx ON prelabel_job_datasets (dataset_id);

CREATE TABLE prelabel_job_images (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id             bigint NOT NULL REFERENCES prelabel_jobs (id) ON DELETE CASCADE,
    dataset_id         bigint NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    image_id           bigint NOT NULL REFERENCES dataset_images (id) ON DELETE CASCADE,
    position           integer NOT NULL CHECK (position >= 0),
    rel_path           text NOT NULL,
    file_name          text NOT NULL,
    width              integer,
    height             integer,
    role               text NOT NULL CHECK (role IN ('target', 'ok_sample', 'ok_reference')),
    status             text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'failed')),
    last_step_index    integer NOT NULL DEFAULT -1,
    error              text NOT NULL DEFAULT '',
    boxes              jsonb NOT NULL DEFAULT '[]',
    step_outputs       jsonb NOT NULL DEFAULT '{}',
    image_verdict      jsonb,
    heatmap_path       text NOT NULL DEFAULT '',
    updated_at         timestamptz NOT NULL DEFAULT now(),
    UNIQUE (job_id, image_id),
    UNIQUE (job_id, position)
);
CREATE INDEX prelabel_job_images_job_role_idx ON prelabel_job_images (job_id, role, position);
CREATE INDEX prelabel_job_images_job_step_idx ON prelabel_job_images (job_id, role, last_step_index, id);

CREATE TABLE prelabel_invocations (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model            text NOT NULL,
    status           text NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    request          jsonb NOT NULL,
    result           jsonb,
    error            text NOT NULL DEFAULT '',
    error_detail     text NOT NULL DEFAULT '',
    node_id          bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    attempts         integer NOT NULL DEFAULT 0,
    lease_expires_at timestamptz,
    created_at       timestamptz NOT NULL DEFAULT now(),
    started_at       timestamptz,
    finished_at      timestamptz
);
CREATE INDEX prelabel_invocations_status_idx ON prelabel_invocations (status, id);
CREATE INDEX prelabel_invocations_model_idx ON prelabel_invocations (model, id DESC);

CREATE TABLE prelabel_weight_uploads (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model          text NOT NULL,
    target_path    text NOT NULL,
    file_name      text NOT NULL,
    file_size      bigint NOT NULL CHECK (file_size > 0),
    received_bytes bigint NOT NULL DEFAULT 0 CHECK (received_bytes >= 0),
    is_archive     boolean NOT NULL DEFAULT false,
    status         text NOT NULL CHECK (status IN ('uploading', 'completed', 'failed', 'canceled')),
    error          text NOT NULL DEFAULT '',
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX prelabel_weight_uploads_model_idx ON prelabel_weight_uploads (model, id DESC);

CREATE TABLE prelabel_weight_downloads (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model            text NOT NULL,
    source           text NOT NULL DEFAULT 'auto',
    status           text NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'canceled')),
    stage            text NOT NULL DEFAULT '',
    progress_bytes   bigint NOT NULL DEFAULT 0,
    total_bytes      bigint NOT NULL DEFAULT 0,
    message          text NOT NULL DEFAULT '',
    error            text NOT NULL DEFAULT '',
    error_detail     text NOT NULL DEFAULT '',
    node_id          bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    attempts         integer NOT NULL DEFAULT 0,
    lease_expires_at timestamptz,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    started_at       timestamptz,
    finished_at      timestamptz
);
CREATE INDEX prelabel_weight_downloads_status_idx ON prelabel_weight_downloads (status, id);
CREATE INDEX prelabel_weight_downloads_model_idx ON prelabel_weight_downloads (model, id DESC);

CREATE TABLE prelabel_node_capabilities (
    node_id      bigint PRIMARY KEY REFERENCES compute_nodes (id) ON DELETE CASCADE,
    models_dir   text NOT NULL DEFAULT '',
    capabilities jsonb NOT NULL DEFAULT '{}',
    reported_at  timestamptz NOT NULL DEFAULT now()
);

-- Extend reviews so pre-annotation jobs can create ready reviews with AI rationale metadata.
ALTER TABLE reviews
    ADD COLUMN source_kind text NOT NULL DEFAULT 'model' CHECK (source_kind IN ('model', 'prelabel')),
    ADD COLUMN prelabel_job_id bigint REFERENCES prelabel_jobs (id) ON DELETE SET NULL,
    ADD COLUMN prelabel_ref jsonb;
CREATE INDEX reviews_prelabel_job_idx ON reviews (prelabel_job_id);

-- Keep review_images and recycled_review_images column-identical (TestIntegrationRecycledTablesMatch).
ALTER TABLE review_images ADD COLUMN ai_metadata jsonb;
ALTER TABLE recycled_review_images ADD COLUMN ai_metadata jsonb;
