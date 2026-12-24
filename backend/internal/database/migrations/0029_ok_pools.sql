-- 0029_ok_pools: project-scoped OK sample repositories (two-stage staging -> verified pool,
-- domain-aware zero-copy dataset_images references, async DINO dedup/LOO audit queue,
-- and immutable ok-v1/v2 snapshots for reproducible anomaly detection model building).

CREATE TABLE ok_pools (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id         bigint NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    name               text NOT NULL,
    description        text NOT NULL DEFAULT '',
    domain_rule        jsonb NOT NULL DEFAULT '{"mode":"leaf_folder"}'::jsonb,
    min_domain_samples integer NOT NULL DEFAULT 20 CHECK (min_domain_samples >= 1),
    snapshot_seq       integer NOT NULL DEFAULT 0 CHECK (snapshot_seq >= 0),
    deleted_at         timestamptz,
    created_at         timestamptz NOT NULL DEFAULT now(),
    updated_at         timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX ok_pools_project_name_key
    ON ok_pools (project_id, lower(name)) WHERE deleted_at IS NULL;
CREATE INDEX ok_pools_project_idx
    ON ok_pools (project_id, id) WHERE deleted_at IS NULL;

CREATE TABLE ok_pool_items (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pool_id          bigint NOT NULL REFERENCES ok_pools (id) ON DELETE CASCADE,
    dataset_id       bigint NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    image_id         bigint NOT NULL REFERENCES dataset_images (id) ON DELETE CASCADE,
    domain_key       text NOT NULL DEFAULT 'default',
    status           text NOT NULL CHECK (status IN ('staging', 'verified', 'rejected')),
    source_kind      text NOT NULL CHECK (source_kind IN (
                         'manual_upload', 'dataset_empty', 'dataset_subfolder',
                         'review_p3_ok', 'review_p2_fp', 'unlabeled_screen', 'other'
                     )),
    source_meta      jsonb NOT NULL DEFAULT '{}'::jsonb,
    loo_score        double precision,
    loo_rank_pct     double precision,
    dedup_cluster_id text NOT NULL DEFAULT '',
    is_dedup_kept    boolean NOT NULL DEFAULT true,
    audit_heatmap    text NOT NULL DEFAULT '',
    note             text NOT NULL DEFAULT '',
    verified_at      timestamptz,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (pool_id, image_id)
);
CREATE INDEX ok_pool_items_pool_status_domain_idx
    ON ok_pool_items (pool_id, status, domain_key, loo_score DESC NULLS LAST, id DESC);
CREATE INDEX ok_pool_items_dataset_idx
    ON ok_pool_items (dataset_id);

CREATE TABLE ok_pool_audits (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pool_id          bigint NOT NULL REFERENCES ok_pools (id) ON DELETE CASCADE,
    scope            text NOT NULL DEFAULT 'staging' CHECK (scope IN ('staging', 'verified', 'all')),
    domain_keys      jsonb NOT NULL DEFAULT '[]'::jsonb,
    options          jsonb NOT NULL DEFAULT '{}'::jsonb,
    status           text NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'canceled')),
    stage            text NOT NULL DEFAULT '',
    progress_done    integer NOT NULL DEFAULT 0,
    progress_total   integer NOT NULL DEFAULT 0,
    target_node_id   bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    target_device    text NOT NULL DEFAULT '',
    node_id          bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    attempts         integer NOT NULL DEFAULT 0,
    lease_expires_at timestamptz,
    summary          jsonb NOT NULL DEFAULT '{}'::jsonb,
    error            text NOT NULL DEFAULT '',
    error_detail     text NOT NULL DEFAULT '',
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    started_at       timestamptz,
    finished_at      timestamptz
);
CREATE INDEX ok_pool_audits_pool_idx
    ON ok_pool_audits (pool_id, id DESC);
CREATE UNIQUE INDEX ok_pool_audits_active_pool_idx
    ON ok_pool_audits (pool_id) WHERE status IN ('queued', 'running');
CREATE INDEX ok_pool_audits_queue_idx
    ON ok_pool_audits (id) WHERE status = 'queued';
CREATE INDEX ok_pool_audits_running_idx
    ON ok_pool_audits (lease_expires_at) WHERE status = 'running';

CREATE TABLE ok_pool_snapshots (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pool_id        bigint NOT NULL REFERENCES ok_pools (id) ON DELETE CASCADE,
    project_id     bigint NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    version        integer NOT NULL CHECK (version > 0),
    description    text NOT NULL DEFAULT '',
    image_count    integer NOT NULL DEFAULT 0 CHECK (image_count >= 0),
    domain_counts  jsonb NOT NULL DEFAULT '{}'::jsonb,
    manifest_hash  text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (pool_id, version)
);
CREATE INDEX ok_pool_snapshots_project_idx
    ON ok_pool_snapshots (project_id, id DESC);

CREATE TABLE ok_pool_snapshot_items (
    snapshot_id  bigint NOT NULL REFERENCES ok_pool_snapshots (id) ON DELETE CASCADE,
    dataset_id   bigint NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    image_id     bigint NOT NULL REFERENCES dataset_images (id) ON DELETE CASCADE,
    domain_key   text NOT NULL,
    rel_path     text NOT NULL,
    width        integer,
    height       integer,
    PRIMARY KEY (snapshot_id, image_id)
);
CREATE INDEX ok_pool_snapshot_items_domain_idx
    ON ok_pool_snapshot_items (snapshot_id, domain_key);
