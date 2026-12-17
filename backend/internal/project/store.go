package project

import (
	"context"
	"errors"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
)

// querier is implemented by *pgxpool.Pool and pgx.Tx.
type querier interface {
	Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}

// projectSelect reads projects with the totals over their datasets; append
// a WHERE clause that includes projectLive, then projectGroupBy.
// project_datasets only links projects and datasets in use (the links of
// one in the recycle bin are kept in recycled_project_datasets).
const projectSelect = `SELECT p.id, p.name, p.description, p.created_at, p.updated_at,
		p.label_taxonomy_id, coalesce(lt.name, ''),
		count(d.id), coalesce(sum(d.image_count), 0), coalesce(sum(d.annotated_count), 0),
		coalesce(sum(d.empty_count), 0), coalesce(sum(d.invalid_count), 0), coalesce(sum(d.object_count), 0),
		coalesce(sum(d.total_bytes), 0)::bigint
	FROM projects p
	LEFT JOIN label_taxonomies lt ON lt.id = p.label_taxonomy_id
	LEFT JOIN project_datasets pd ON pd.project_id = p.id
	LEFT JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL`

const projectGroupBy = ` GROUP BY p.id, lt.name`

// projectLive is the condition (on projects p) of a project that is not
// in the recycle bin. A project goes there only when it is deleted while
// models of it are in the bin (recycle.go); every query but those of
// recycle.go treats it as gone.
const projectLive = "p.deleted_at IS NULL"

func scanProject(row pgx.Row) (Project, error) {
	var p Project
	err := row.Scan(&p.ID, &p.Name, &p.Description, &p.CreatedAt, &p.UpdatedAt,
		&p.LabelTaxonomyID, &p.LabelTaxonomyName,
		&p.DatasetCount, &p.ImageCount,
		&p.AnnotatedCount, &p.EmptyCount, &p.InvalidCount, &p.ObjectCount, &p.TotalBytes)
	if errors.Is(err, pgx.ErrNoRows) {
		return p, errProjectNotFound
	}
	p.CreatedAt, p.UpdatedAt = p.CreatedAt.UTC(), p.UpdatedAt.UTC()
	p.Covers = []Cover{}
	return p, err
}

func queryProject(ctx context.Context, q querier, id int64) (Project, error) {
	return scanProject(q.QueryRow(ctx, projectSelect+" WHERE p.id = $1 AND "+projectLive+projectGroupBy, id))
}

func queryProjects(ctx context.Context, q querier, search string) ([]Project, error) {
	rows, err := q.Query(ctx, projectSelect+`
		WHERE `+projectLive+` AND ($1 = '' OR strpos(lower(p.name), lower($1)) > 0 OR strpos(lower(p.description), lower($1)) > 0)`+
		projectGroupBy+` ORDER BY p.updated_at DESC, p.id DESC`, search)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (Project, error) { return scanProject(row) })
}

// Lock order: a transaction that changes project_datasets first locks the
// rows of the datasets involved, then those of the projects, each in ID
// order (FOR NO KEY UPDATE: the rows stay readable and referenceable). A
// link changes only while its dataset and its project are both locked, so
// membership changes serialize per dataset and per project, and cannot
// deadlock with each other.

// lockRows locks the rows of table (datasets or projects) with the given
// IDs, which must be sorted, and returns the IDs that exist and are not in
// the recycle bin (rows in it are locked too).
func lockRows(ctx context.Context, q querier, table string, ids []int64) ([]int64, error) {
	if len(ids) == 0 {
		return nil, nil
	}
	// Locking those in the bin too makes a row moved out of it meanwhile
	// count: after the wait the row is read again.
	rows, err := q.Query(ctx, "SELECT id, deleted_at IS NULL FROM "+table+" WHERE id = ANY($1) ORDER BY id FOR NO KEY UPDATE", ids)
	if err != nil {
		return nil, err
	}
	var live []int64
	var id int64
	var inUse bool
	_, err = pgx.ForEachRow(rows, []any{&id, &inUse}, func() error {
		if inUse {
			live = append(live, id)
		}
		return nil
	})
	return live, err
}

// lockOne locks one row of table and reports whether it exists (and is
// not in the recycle bin).
func lockOne(ctx context.Context, q querier, table string, id int64) (bool, error) {
	found, err := lockRows(ctx, q, table, []int64{id})
	return len(found) == 1, err
}

// touchProjects marks locked projects as updated (their datasets changed).
func touchProjects(ctx context.Context, q querier, ids []int64) error {
	if len(ids) == 0 {
		return nil
	}
	_, err := q.Exec(ctx, "UPDATE projects SET updated_at = now() WHERE id = ANY($1)", ids)
	return err
}

// Name of the unique index on projects, used to explain violations.
const projectsNameKey = "projects_name_key"

// checkNameFree fails with errNameTaken if another project (not exceptID)
// already uses name, ignoring case. Projects in the recycle bin do not
// hold their names.
func checkNameFree(ctx context.Context, q querier, name string, exceptID int64) error {
	var exists bool
	err := q.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM projects
		WHERE lower(name) = lower($1) AND id <> $2 AND deleted_at IS NULL)`,
		name, exceptID).Scan(&exists)
	if err != nil {
		return err
	}
	if exists {
		return errNameTaken
	}
	return nil
}

// uniqueViolation turns a violation of the unique name index (the check
// before the write can race) into errNameTaken.
func uniqueViolation(err error) error {
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) && pgErr.Code == "23505" && pgErr.ConstraintName == projectsNameKey {
		return errNameTaken
	}
	return err
}

// queryCovers returns up to 4 images per project for the card mosaic: the
// first images (in image order) of its first datasets with images (in the
// order they were added), taken in turns so the mosaic shows several
// datasets.
func queryCovers(ctx context.Context, q querier, ids []int64) (map[int64][]Cover, error) {
	rows, err := q.Query(ctx, `SELECT ps.id, c.dataset_id, c.id, c.size_bytes, c.mod_time
		FROM unnest($1::bigint[]) AS ps (id)
		CROSS JOIN LATERAL (SELECT pd.dataset_id, pd.created_at FROM project_datasets pd
			JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL
			WHERE pd.project_id = ps.id AND d.image_count > 0
			ORDER BY pd.created_at, pd.dataset_id LIMIT 4) ds
		CROSS JOIN LATERAL (SELECT dataset_id, id, size_bytes, mod_time, sort_key FROM dataset_images
			WHERE dataset_id = ds.dataset_id ORDER BY `+dataset.ImageOrder+` LIMIT 4) c
		ORDER BY ps.id, ds.created_at, ds.dataset_id, c.sort_key, c.id`, ids)
	if err != nil {
		return nil, err
	}
	// Per project, the images of each dataset in order.
	perDataset := make(map[int64][][]Cover)
	var projectID, datasetID, id, size int64
	var mod time.Time
	_, err = pgx.ForEachRow(rows, []any{&projectID, &datasetID, &id, &size, &mod}, func() error {
		groups := perDataset[projectID]
		if n := len(groups); n == 0 || groups[n-1][0].DatasetID != datasetID {
			groups = append(groups, nil)
		}
		last := len(groups) - 1
		groups[last] = append(groups[last], Cover{DatasetID: datasetID, ID: id, Version: dataset.ImageVersion(size, mod)})
		perDataset[projectID] = groups
		return nil
	})
	if err != nil {
		return nil, err
	}
	out := make(map[int64][]Cover, len(perDataset))
	for projectID, groups := range perDataset {
		out[projectID] = interleave(groups, 4)
	}
	return out, nil
}

// interleave takes one item from each group in turn until it has max
// items or the groups are exhausted.
func interleave[T any](groups [][]T, max int) []T {
	var out []T
	for i := 0; len(out) < max; i++ {
		took := false
		for _, g := range groups {
			if i < len(g) && len(out) < max {
				out = append(out, g[i])
				took = true
			}
		}
		if !took {
			break
		}
	}
	return out
}

// modelStats are the model counter and the latest model of a project.
type modelStats struct {
	count  int
	latest ModelRef
}

// queryModelStats returns the models of the given projects: how many, and
// the one with the highest version. Projects without models are missing.
// Models in the recycle bin do not count.
func queryModelStats(ctx context.Context, q querier, ids []int64) (map[int64]modelStats, error) {
	// The window function runs before DISTINCT ON keeps the first row (the
	// highest version) of each project.
	rows, err := q.Query(ctx, `SELECT DISTINCT ON (project_id) project_id, count(*) OVER (PARTITION BY project_id),
			id, version, yolo_version, created_at
		FROM models WHERE project_id = ANY($1) AND deleted_at IS NULL
		ORDER BY project_id, version DESC`, ids)
	if err != nil {
		return nil, err
	}
	out := map[int64]modelStats{}
	var projectID int64
	var st modelStats
	_, err = pgx.ForEachRow(rows, []any{&projectID, &st.count, &st.latest.ID, &st.latest.Version, &st.latest.YOLOVersion,
		&st.latest.CreatedAt}, func() error {
		st.latest.CreatedAt = st.latest.CreatedAt.UTC()
		out[projectID] = st
		return nil
	})
	return out, err
}

// dataVersionStats are the data version counter and the latest data
// version of a project.
type dataVersionStats struct {
	count  int
	latest DataVersionRef
}

// queryDataVersionStats returns the data versions of the given projects
// that are not in the recycle bin, in any state: how many, and the one with
// the highest version. Projects without any are missing. (Plain SQL on
// data_versions: package dataversion imports this one.)
func queryDataVersionStats(ctx context.Context, q querier, ids []int64) (map[int64]dataVersionStats, error) {
	rows, err := q.Query(ctx, `SELECT DISTINCT ON (project_id) project_id, count(*) OVER (PARTITION BY project_id),
			id, version, status, created_at
		FROM data_versions WHERE project_id = ANY($1) AND deleted_at IS NULL
		ORDER BY project_id, version DESC`, ids)
	if err != nil {
		return nil, err
	}
	out := map[int64]dataVersionStats{}
	var projectID int64
	var st dataVersionStats
	_, err = pgx.ForEachRow(rows, []any{&projectID, &st.count, &st.latest.ID, &st.latest.Version, &st.latest.Status,
		&st.latest.CreatedAt}, func() error {
		st.latest.CreatedAt = st.latest.CreatedAt.UTC()
		out[projectID] = st
		return nil
	})
	return out, err
}

// countDataVersions returns the number of data versions of a project in
// use (any state) and in the recycle bin.
func countDataVersions(ctx context.Context, q querier, projectID int64) (live, trashed int, err error) {
	err = q.QueryRow(ctx, `SELECT count(*) FILTER (WHERE deleted_at IS NULL), count(*) FILTER (WHERE deleted_at IS NOT NULL)
		FROM data_versions WHERE project_id = $1`, projectID).Scan(&live, &trashed)
	return live, trashed, err
}

// countModels returns the number of models of a project in use and in
// the recycle bin.
func countModels(ctx context.Context, q querier, projectID int64) (live, trashed int, err error) {
	err = q.QueryRow(ctx, `SELECT count(*) FILTER (WHERE deleted_at IS NULL), count(*) FILTER (WHERE deleted_at IS NOT NULL)
		FROM models WHERE project_id = $1`, projectID).Scan(&live, &trashed)
	return live, trashed, err
}

// countTrainingJobs returns the number of training jobs of a project.
func countTrainingJobs(ctx context.Context, q querier, projectID int64) (count int, err error) {
	err = q.QueryRow(ctx, `SELECT count(*) FROM training_jobs WHERE project_id = $1`, projectID).Scan(&count)
	return count, err
}

// countEvaluations returns the number of evaluation tasks of a project.
func countEvaluations(ctx context.Context, q querier, projectID int64) (count int, err error) {
	err = q.QueryRow(ctx, `SELECT count(*) FROM evaluations WHERE project_id = $1`, projectID).Scan(&count)
	return count, err
}

func queryLabels(ctx context.Context, q querier, projectID int64) ([]Label, error) {
	rows, err := q.Query(ctx, `SELECT l.key, sum(l.value::bigint)::bigint, count(*), count(DISTINCT i.dataset_id)
		FROM project_datasets pd
		JOIN datasets d ON d.id = pd.dataset_id AND d.deleted_at IS NULL
		JOIN dataset_images i ON i.dataset_id = pd.dataset_id
		CROSS JOIN LATERAL jsonb_each_text(i.label_counts) AS l
		WHERE pd.project_id = $1
		GROUP BY l.key
		ORDER BY 2 DESC, 1`, projectID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, pgx.RowToStructByPos[Label])
}
