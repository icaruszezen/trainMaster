-- 0030_review_ok_sample: manual OK sample flag on review images (orthogonal to
-- pending/approved/needs_sample) and review_manual_ok provenance in ok_pool_items.

-- Keep review_images and recycled_review_images column-identical (TestIntegrationRecycledTablesMatch).
ALTER TABLE review_images
    ADD COLUMN ok_sample boolean NOT NULL DEFAULT false;

ALTER TABLE recycled_review_images
    ADD COLUMN ok_sample boolean NOT NULL DEFAULT false;

CREATE INDEX review_images_ok_sample_idx
    ON review_images (review_id, position) WHERE ok_sample;

ALTER TABLE ok_pool_items
    DROP CONSTRAINT IF EXISTS ok_pool_items_source_kind_check;

ALTER TABLE ok_pool_items
    ADD CONSTRAINT ok_pool_items_source_kind_check CHECK (source_kind IN (
        'manual_upload', 'dataset_empty', 'dataset_subfolder',
        'review_p3_ok', 'review_p2_fp', 'review_manual_ok',
        'unlabeled_screen', 'other'
    ));
