-- 0025_prelabel_industrial_pipeline: native industrial defect auto-label pipeline support.
--
-- Adds:
--   - Stage 1 data check summary & Stage 2 OK calibration metadata on prelabel_jobs
--   - Raw float anomaly score map path, per-image nearest OK reference link, image-level
--     pose/completeness warnings (red flags, never written into defect classes), and full
--     per-box VLM audit trace records on prelabel_job_images
--   - Non-destructive annotation snapshots (prelabel_job_annotations + prelabel_job_annotation_images)
--     enabling instant threshold/post-processing recompute and independent VLM re-labeling
--     without re-running anomaly modeling or overwriting source detections.

CREATE TABLE prelabel_job_annotations (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id              bigint NOT NULL REFERENCES prelabel_jobs (id) ON DELETE CASCADE,
    version_no          integer NOT NULL CHECK (version_no >= 1),
    name                text NOT NULL,
    kind                text NOT NULL CHECK (kind IN ('initial', 'threshold_recompute', 'vlm_relabel')),
    source_ann_id       bigint REFERENCES prelabel_job_annotations (id) ON DELETE SET NULL,
    is_active           boolean NOT NULL DEFAULT false,
    vlm_labeled         boolean NOT NULL DEFAULT false,
    params              jsonb NOT NULL DEFAULT '{}',
    summary             jsonb NOT NULL DEFAULT '{}',
    funnel              jsonb NOT NULL DEFAULT '{}',
    generated_review_id bigint REFERENCES reviews (id) ON DELETE SET NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    UNIQUE (job_id, version_no)
);
CREATE INDEX prelabel_job_annotations_job_idx ON prelabel_job_annotations (job_id, version_no DESC);
CREATE UNIQUE INDEX prelabel_job_annotations_active_idx ON prelabel_job_annotations (job_id) WHERE is_active;

CREATE TABLE prelabel_job_annotation_images (
    annotation_id    bigint NOT NULL REFERENCES prelabel_job_annotations (id) ON DELETE CASCADE,
    job_image_id     bigint NOT NULL REFERENCES prelabel_job_images (id) ON DELETE CASCADE,
    boxes            jsonb NOT NULL DEFAULT '[]',
    image_flags      jsonb NOT NULL DEFAULT '[]',
    pose_summary     jsonb,
    complete_summary jsonb,
    vlm_records      jsonb NOT NULL DEFAULT '[]',
    PRIMARY KEY (annotation_id, job_image_id)
);
CREATE INDEX prelabel_job_annotation_images_img_idx ON prelabel_job_annotation_images (job_image_id);

ALTER TABLE prelabel_jobs
    ADD COLUMN data_check           jsonb NOT NULL DEFAULT '{}',
    ADD COLUMN calibration          jsonb NOT NULL DEFAULT '{}',
    ADD COLUMN active_annotation_id bigint REFERENCES prelabel_job_annotations (id) ON DELETE SET NULL;

ALTER TABLE prelabel_job_images
    ADD COLUMN raw_heatmap_path      text NOT NULL DEFAULT '',
    ADD COLUMN nearest_ok_dataset_id bigint REFERENCES datasets (id) ON DELETE SET NULL,
    ADD COLUMN nearest_ok_image_id   bigint REFERENCES dataset_images (id) ON DELETE SET NULL,
    ADD COLUMN nearest_ok_score      double precision,
    ADD COLUMN image_flags           jsonb NOT NULL DEFAULT '[]',
    ADD COLUMN pose_summary          jsonb,
    ADD COLUMN complete_summary      jsonb,
    ADD COLUMN vlm_records           jsonb NOT NULL DEFAULT '[]';
