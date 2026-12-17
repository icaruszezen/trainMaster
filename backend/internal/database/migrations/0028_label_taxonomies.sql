-- 0028_label_taxonomies: reusable multi-set label taxonomies with flexible
-- hierarchy (groups + selectable classes up to depth 4), colors, 20-slot
-- hotkeys, aliases, defect definitions/tips, optional strict annotation mode,
-- and soft binding from projects (preserving projects.classes & YOLO IDs).

CREATE TABLE label_taxonomies (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL CHECK (btrim(name) <> ''),
    description text NOT NULL DEFAULT '',
    strict_mode boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX label_taxonomies_name_lower_key
    ON label_taxonomies (lower(name));

CREATE TABLE label_taxonomy_nodes (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    taxonomy_id         bigint NOT NULL REFERENCES label_taxonomies (id) ON DELETE CASCADE,
    parent_id           bigint REFERENCES label_taxonomy_nodes (id) ON DELETE CASCADE,
    kind                text NOT NULL DEFAULT 'class' CHECK (kind IN ('group', 'class')),
    name                text NOT NULL CHECK (btrim(name) <> ''),
    display_name        text NOT NULL DEFAULT '',
    color               text NOT NULL DEFAULT '',
    hotkey              text NOT NULL DEFAULT '',
    aliases             jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(aliases) = 'array'),
    description         text NOT NULL DEFAULT '',
    distinguishing_tips text NOT NULL DEFAULT '',
    archived            boolean NOT NULL DEFAULT false,
    sort_order          integer NOT NULL DEFAULT 0,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    CHECK (parent_id IS NULL OR parent_id <> id),
    CHECK (kind = 'class' OR (hotkey = '' AND aliases = '[]'::jsonb))
);

CREATE INDEX label_taxonomy_nodes_tree_idx
    ON label_taxonomy_nodes (taxonomy_id, parent_id, sort_order, id);

CREATE UNIQUE INDEX label_taxonomy_nodes_class_name_key
    ON label_taxonomy_nodes (taxonomy_id, name)
    WHERE kind = 'class';

CREATE UNIQUE INDEX label_taxonomy_nodes_hotkey_key
    ON label_taxonomy_nodes (taxonomy_id, hotkey)
    WHERE kind = 'class' AND hotkey <> '';

ALTER TABLE projects
    ADD COLUMN label_taxonomy_id bigint REFERENCES label_taxonomies (id) ON DELETE SET NULL;

CREATE INDEX projects_label_taxonomy_idx
    ON projects (label_taxonomy_id)
    WHERE deleted_at IS NULL AND label_taxonomy_id IS NOT NULL;
