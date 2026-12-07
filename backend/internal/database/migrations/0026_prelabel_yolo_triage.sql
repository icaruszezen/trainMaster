-- 0026_prelabel_yolo_triage: YOLO triage routing, domain grouping, and review bucket/risk sorting.
--
-- Adds:
--   - domain_group, route_flags, triage_bucket, and risk_score on prelabel_job_images
--     for multi-condition visual domain grouping, per-image IF/ELSE branch routing masks,
--     and 5-tier AI triage prioritization (p0_leak / p1_suspect / p2_yolo_fp / p2_yolo_ok / p3_ok)
--   - ai_bucket and ai_risk_score on review_images (and recycled_review_images) with a composite
--     index for instant bucket filtering and descending risk-score sorting inside unified review tasks.

ALTER TABLE prelabel_job_images
    ADD COLUMN domain_group  text NOT NULL DEFAULT '',
    ADD COLUMN route_flags   jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN triage_bucket text NOT NULL DEFAULT '',
    ADD COLUMN risk_score    double precision NOT NULL DEFAULT 0;

CREATE INDEX prelabel_job_images_job_domain_idx
    ON prelabel_job_images (job_id, domain_group)
    WHERE role = 'target';

CREATE INDEX prelabel_job_images_job_bucket_risk_idx
    ON prelabel_job_images (job_id, triage_bucket, risk_score DESC, position)
    WHERE role = 'target';

-- Keep review_images and recycled_review_images column-identical (TestIntegrationRecycledTablesMatch).
ALTER TABLE review_images
    ADD COLUMN ai_bucket     text NOT NULL DEFAULT '',
    ADD COLUMN ai_risk_score double precision NOT NULL DEFAULT 0;

ALTER TABLE recycled_review_images
    ADD COLUMN ai_bucket     text NOT NULL DEFAULT '',
    ADD COLUMN ai_risk_score double precision NOT NULL DEFAULT 0;

CREATE INDEX review_images_bucket_risk_idx
    ON review_images (review_id, ai_bucket, ai_risk_score DESC, position);
