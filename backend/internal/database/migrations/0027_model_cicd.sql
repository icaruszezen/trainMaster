-- 0027_model_cicd: Model CI/CD automated iteration pipelines, project-level class
-- visual profiles (VLM auto-summarized from labeled samples), and compute node
-- pinning on training_jobs and evaluations.

-- 1. Project-level class visual profiles: stores Chinese visual definitions and
-- distinguishing tips per class (auto-summarized by VLM from labeled samples in
-- the project, or manually edited). Kept in a separate table so projects.classes
-- and dataversion.ClassVersion hashes remain strictly backward-compatible.
CREATE TABLE project_class_profiles (
    project_id          bigint NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    class_name          text NOT NULL,
    display_name        text NOT NULL DEFAULT '',
    visual_description  text NOT NULL DEFAULT '',
    distinguishing_tips text NOT NULL DEFAULT '',
    source              text NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'vlm_auto')),
    sample_count        integer NOT NULL DEFAULT 0 CHECK (sample_count >= 0),
    sample_refs         jsonb NOT NULL DEFAULT '[]'::jsonb,
    vlm_preset_id       bigint REFERENCES prelabel_vlm_presets (id) ON DELETE SET NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, class_name)
);
CREATE INDEX project_class_profiles_project_idx ON project_class_profiles (project_id);

-- 2. Model CI/CD pipelines: outer orchestration loop wrapping an existing AI
-- pipeline template (e.g. YOLO leak triage) with post-triage VLM true-label
-- classification, cumulative dataset review versioning, frozen DataVersion
-- construction, automatic YOLO retraining, optional golden evaluation +
-- anti-regression gating, and optional ONNX export.
CREATE TABLE cicd_pipelines (
    id                     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id             bigint NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    name                   text NOT NULL,
    description            text NOT NULL DEFAULT '',
    status                 text NOT NULL DEFAULT 'draft' CHECK (status IN (
                               'draft', 'running', 'waiting_review', 'paused', 'completed', 'stopped', 'failed'
                           )),
    pipeline_template_id   bigint REFERENCES ai_pipeline_templates (id) ON DELETE SET NULL,
    pipeline_template_name text NOT NULL DEFAULT '',
    pipeline_graph         jsonb NOT NULL DEFAULT '{}'::jsonb,
    yolo_node_ids          jsonb NOT NULL DEFAULT '[]'::jsonb,
    mining_dataset_ids     jsonb NOT NULL DEFAULT '[]'::jsonb,
    ok_selection           jsonb NOT NULL DEFAULT '{}'::jsonb,
    initial_model_id       bigint REFERENCES models (id) ON DELETE SET NULL,
    current_model_id       bigint REFERENCES models (id) ON DELETE SET NULL,
    best_model_id          bigint REFERENCES models (id) ON DELETE SET NULL,
    baseline_evaluation_id bigint REFERENCES evaluations (id) ON DELETE SET NULL,
    baseline_eval_summary  jsonb NOT NULL DEFAULT '{}'::jsonb,
    vlm_relabel_config     jsonb NOT NULL DEFAULT '{}'::jsonb,
    data_config            jsonb NOT NULL DEFAULT '{}'::jsonb,
    training_config        jsonb NOT NULL DEFAULT '{}'::jsonb,
    evaluation_config      jsonb NOT NULL DEFAULT '{}'::jsonb,
    delivery_config        jsonb NOT NULL DEFAULT '{}'::jsonb,
    loop_config            jsonb NOT NULL DEFAULT '{}'::jsonb,
    compute_config         jsonb NOT NULL DEFAULT '{}'::jsonb,
    target_max_rounds      integer NOT NULL DEFAULT 3 CHECK (target_max_rounds >= 1),
    current_round          integer NOT NULL DEFAULT 0 CHECK (current_round >= 0),
    completed_rounds       integer NOT NULL DEFAULT 0 CHECK (completed_rounds >= 0),
    no_improve_streak      integer NOT NULL DEFAULT 0 CHECK (no_improve_streak >= 0),
    stop_reason            text NOT NULL DEFAULT '',
    error                  text NOT NULL DEFAULT '',
    error_detail           text NOT NULL DEFAULT '',
    created_at             timestamptz NOT NULL DEFAULT now(),
    updated_at             timestamptz NOT NULL DEFAULT now(),
    started_at             timestamptz,
    finished_at            timestamptz
);
CREATE INDEX cicd_pipelines_project_idx ON cicd_pipelines (project_id, id DESC);
CREATE INDEX cicd_pipelines_status_idx ON cicd_pipelines (status, id);

-- 3. Per-round execution records & full lineage snapshots.
CREATE TABLE cicd_rounds (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    cicd_id               bigint NOT NULL REFERENCES cicd_pipelines (id) ON DELETE CASCADE,
    round_no              integer NOT NULL CHECK (round_no >= 1),
    status                text NOT NULL DEFAULT 'queued' CHECK (status IN (
                              'queued', 'running', 'waiting_review', 'succeeded', 'failed', 'canceled', 'skipped_converged'
                          )),
    stage                 text NOT NULL DEFAULT '' CHECK (stage IN (
                              '', 'class_profiling', 'baseline_eval', 'prelabeling', 'vlm_labeling',
                              'waiting_review', 'merging_dataset', 'building_dataversion',
                              'training', 'evaluating', 'exporting', 'completed'
                          )),
    input_model_id        bigint REFERENCES models (id) ON DELETE SET NULL,
    prelabel_job_id       bigint REFERENCES prelabel_jobs (id) ON DELETE SET NULL,
    review_id             bigint REFERENCES reviews (id) ON DELETE SET NULL,
    dataset_version_ids   jsonb NOT NULL DEFAULT '{}'::jsonb,
    data_version_id       bigint REFERENCES data_versions (id) ON DELETE SET NULL,
    training_job_id       bigint REFERENCES training_jobs (id) ON DELETE SET NULL,
    output_model_id       bigint REFERENCES models (id) ON DELETE SET NULL,
    evaluation_id         bigint REFERENCES evaluations (id) ON DELETE SET NULL,
    export_id             bigint REFERENCES model_exports (id) ON DELETE SET NULL,
    triage_summary        jsonb NOT NULL DEFAULT '{}'::jsonb,
    vlm_label_summary     jsonb NOT NULL DEFAULT '{}'::jsonb,
    dataset_summary       jsonb NOT NULL DEFAULT '{}'::jsonb,
    training_summary      jsonb NOT NULL DEFAULT '{}'::jsonb,
    eval_summary          jsonb NOT NULL DEFAULT '{}'::jsonb,
    promotion_status      text NOT NULL DEFAULT 'pending' CHECK (promotion_status IN (
                              'pending', 'promoted', 'rejected_regression', 'skipped'
                          )),
    promotion_reason      text NOT NULL DEFAULT '',
    error                 text NOT NULL DEFAULT '',
    error_detail          text NOT NULL DEFAULT '',
    created_at            timestamptz NOT NULL DEFAULT now(),
    updated_at            timestamptz NOT NULL DEFAULT now(),
    started_at            timestamptz,
    finished_at           timestamptz,
    UNIQUE (cicd_id, round_no)
);
CREATE INDEX cicd_rounds_cicd_idx ON cicd_rounds (cicd_id, round_no);
CREATE INDEX cicd_rounds_status_idx ON cicd_rounds (status, id);

-- 4. Per-image VLM true-label classification audit trail for each CI/CD round.
CREATE TABLE cicd_round_vlm_items (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    round_id          bigint NOT NULL REFERENCES cicd_rounds (id) ON DELETE CASCADE,
    dataset_id        bigint NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    image_id          bigint NOT NULL REFERENCES dataset_images (id) ON DELETE CASCADE,
    prelabel_image_id bigint,
    rel_path          text NOT NULL DEFAULT '',
    file_name         text NOT NULL DEFAULT '',
    source_bucket     text NOT NULL DEFAULT '',
    risk_score        double precision NOT NULL DEFAULT 0,
    input_boxes       jsonb NOT NULL DEFAULT '[]'::jsonb,
    classified_boxes  jsonb NOT NULL DEFAULT '[]'::jsonb,
    vlm_records       jsonb NOT NULL DEFAULT '[]'::jsonb,
    accepted_count    integer NOT NULL DEFAULT 0,
    rejected_count    integer NOT NULL DEFAULT 0,
    status            text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'failed')),
    error             text NOT NULL DEFAULT '',
    created_at        timestamptz NOT NULL DEFAULT now(),
    updated_at        timestamptz NOT NULL DEFAULT now(),
    UNIQUE (round_id, image_id)
);
CREATE INDEX cicd_round_vlm_items_round_idx
    ON cicd_round_vlm_items (round_id, accepted_count DESC, risk_score DESC, id);

-- 5. Compute node pinning on training_jobs and evaluations so CI/CD loops can
-- consistently target a designated node & GPU device.
ALTER TABLE training_jobs
    ADD COLUMN target_node_id bigint REFERENCES compute_nodes (id) ON DELETE SET NULL;
CREATE INDEX training_jobs_target_node_idx
    ON training_jobs (target_node_id)
    WHERE status = 'queued' AND target_node_id IS NOT NULL;

ALTER TABLE evaluations
    ADD COLUMN target_node_id bigint REFERENCES compute_nodes (id) ON DELETE SET NULL;
CREATE INDEX evaluations_target_node_idx
    ON evaluations (target_node_id)
    WHERE status = 'queued' AND target_node_id IS NOT NULL;
