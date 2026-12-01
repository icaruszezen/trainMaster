-- 0023_prelabel_services: persistent pre-annotation model serving on selected compute nodes & GPUs,
-- direct exposed HTTP API ports + platform proxy, and node/device/service routing for jobs & invocations.

CREATE TABLE prelabel_services (
    id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name                 text NOT NULL,
    model                text NOT NULL,
    node_id              bigint NOT NULL REFERENCES compute_nodes (id) ON DELETE CASCADE,
    device               text NOT NULL DEFAULT 'cuda:0',
    port                 integer NOT NULL CHECK (port BETWEEN 1024 AND 65535),
    desired_state        text NOT NULL DEFAULT 'running' CHECK (desired_state IN ('running', 'stopped')),
    status               text NOT NULL DEFAULT 'starting' CHECK (status IN ('stopped', 'starting', 'syncing_weights', 'loading', 'running', 'stopping', 'failed')),
    auto_start           boolean NOT NULL DEFAULT true,
    idle_timeout_minutes integer NOT NULL DEFAULT 0 CHECK (idle_timeout_minutes BETWEEN 0 AND 10080),
    default_params       jsonb NOT NULL DEFAULT '{}',
    ok_dataset_id        bigint REFERENCES datasets (id) ON DELETE SET NULL,
    ok_image_ids         bigint[] NOT NULL DEFAULT '{}',
    auth_enabled         boolean NOT NULL DEFAULT false,
    api_key              text NOT NULL DEFAULT '',
    actual_device        text NOT NULL DEFAULT '',
    advertised_host      text NOT NULL DEFAULT '',
    listen_host          text NOT NULL DEFAULT '0.0.0.0',
    memory_bank_size     integer NOT NULL DEFAULT 0,
    requests_total       bigint NOT NULL DEFAULT 0,
    avg_latency_ms       double precision NOT NULL DEFAULT 0,
    last_request_at      timestamptz,
    restart_count        integer NOT NULL DEFAULT 0,
    error                text NOT NULL DEFAULT '',
    error_detail         text NOT NULL DEFAULT '',
    log_tail             text NOT NULL DEFAULT '',
    config_version       bigint NOT NULL DEFAULT 1,
    started_at           timestamptz,
    stopped_at           timestamptz,
    last_heartbeat_at    timestamptz,
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now(),
    UNIQUE (node_id, port)
);
CREATE INDEX prelabel_services_node_status_idx ON prelabel_services (node_id, status);
CREATE INDEX prelabel_services_model_status_idx ON prelabel_services (model, status);

ALTER TABLE prelabel_node_capabilities
    ADD COLUMN serve_host text NOT NULL DEFAULT '',
    ADD COLUMN serve_port_min integer NOT NULL DEFAULT 18100,
    ADD COLUMN serve_port_max integer NOT NULL DEFAULT 18199;

ALTER TABLE prelabel_invocations
    ADD COLUMN target_node_id bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    ADD COLUMN target_device text NOT NULL DEFAULT '',
    ADD COLUMN service_id bigint REFERENCES prelabel_services (id) ON DELETE SET NULL;

ALTER TABLE prelabel_jobs
    ADD COLUMN target_node_id bigint REFERENCES compute_nodes (id) ON DELETE SET NULL,
    ADD COLUMN target_device text NOT NULL DEFAULT '',
    ADD COLUMN service_bindings jsonb NOT NULL DEFAULT '{}';
