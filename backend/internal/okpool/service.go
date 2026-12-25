package okpool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"path"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/icaruszezen/trainmaster/backend/internal/dataset"
	"github.com/icaruszezen/trainmaster/backend/internal/model"
	"github.com/icaruszezen/trainmaster/backend/internal/project"
	"github.com/icaruszezen/trainmaster/backend/internal/storage"
)

const (
	defaultPoolName     = "默认 OK 样本库"
	defaultMinDomSample = 20
	auditLeaseDuration  = 120 * time.Second
	auditReaperInterval = 15 * time.Second
	auditMaxAttempts    = 3
)

// Options wires the dependencies of okpool.Service.
type Options struct {
	DB       *pgxpool.Pool
	Storage  *storage.Storage
	Datasets *dataset.Service
	Projects *project.Service
	Models   *model.Service
	Logger   *slog.Logger
}

// Service manages project-scoped OK sample pools, two-stage curation, async DINO audits, and immutable snapshots.
type Service struct {
	db       *pgxpool.Pool
	storage  *storage.Storage
	datasets *dataset.Service
	projects *project.Service
	models   *model.Service
	log      *slog.Logger

	stopOnce sync.Once
	cancel   context.CancelFunc
	wg       sync.WaitGroup
}

// NewService constructs a Service and registers the ok_pool_audit TaskSource with models (when non-nil).
func NewService(o Options) *Service {
	log := o.Logger
	if log == nil {
		log = slog.Default()
	}
	s := &Service{
		db:       o.DB,
		storage:  o.Storage,
		datasets: o.Datasets,
		projects: o.Projects,
		models:   o.Models,
		log:      log,
	}
	if s.models != nil {
		s.models.AddTaskSource(&auditTaskSource{svc: s})
	}
	return s
}

// Start launches the background lease-expiry reaper for ok_pool_audits.
func (s *Service) Start(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	s.cancel = cancel
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		s.reapLoop(runCtx)
	}()
	return nil
}

// Stop stops background work and waits for goroutines to exit.
func (s *Service) Stop() {
	s.stopOnce.Do(func() {
		if s.cancel != nil {
			s.cancel()
		}
		s.wg.Wait()
	})
}

func (s *Service) ensureProject(ctx context.Context, projectID int64) error {
	if s.projects != nil {
		if err := s.projects.Exists(ctx, projectID); err != nil {
			return &Error{Kind: ErrNotFound, Message: "项目不存在"}
		}
		return nil
	}
	var exists bool
	if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM projects WHERE id = $1 AND deleted_at IS NULL)`, projectID).Scan(&exists); err != nil {
		return err
	}
	if !exists {
		return &Error{Kind: ErrNotFound, Message: "项目不存在"}
	}
	return nil
}

// ListPools returns all active OK pools of a project, auto-creating the project's default pool on first access
// so every project immediately has a ready OK sample repository.
func (s *Service) ListPools(ctx context.Context, projectID int64) ([]Pool, error) {
	if err := s.ensureProject(ctx, projectID); err != nil {
		return nil, err
	}
	pools, err := s.queryPools(ctx, projectID)
	if err != nil {
		return nil, err
	}
	if len(pools) == 0 {
		created, err := s.CreatePool(ctx, projectID, CreatePoolInput{
			Name:        defaultPoolName,
			Description: "项目默认 OK 正样本库，支持多源零拷贝导入、按相机分域与 DINO LOO 净化。",
		})
		if err != nil {
			// Handle race with concurrent first-open requests.
			var pe *Error
			if errors.As(err, &pe) && pe.Kind == ErrConflict {
				return s.queryPools(ctx, projectID)
			}
			return nil, err
		}
		return []Pool{created}, nil
	}
	return pools, nil
}

func (s *Service) queryPools(ctx context.Context, projectID int64) ([]Pool, error) {
	rows, err := s.db.Query(ctx, `SELECT id, project_id, name, description, domain_rule, min_domain_samples, snapshot_seq, created_at, updated_at
		FROM ok_pools WHERE project_id = $1 AND deleted_at IS NULL ORDER BY id ASC`, projectID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]Pool, 0)
	for rows.Next() {
		p, err := scanPool(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	for i := range out {
		if err := s.decoratePool(ctx, &out[i]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// GetPool returns one pool with live domain coverage, latest audit, and latest snapshot.
func (s *Service) GetPool(ctx context.Context, projectID, poolID int64) (Pool, error) {
	if err := s.ensureProject(ctx, projectID); err != nil {
		return Pool{}, err
	}
	row := s.db.QueryRow(ctx, `SELECT id, project_id, name, description, domain_rule, min_domain_samples, snapshot_seq, created_at, updated_at
		FROM ok_pools WHERE id = $1 AND project_id = $2 AND deleted_at IS NULL`, poolID, projectID)
	p, err := scanPool(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return Pool{}, &Error{Kind: ErrNotFound, Message: "OK 样本库不存在"}
	}
	if err != nil {
		return Pool{}, err
	}
	if err := s.decoratePool(ctx, &p); err != nil {
		return Pool{}, err
	}
	return p, nil
}

type poolScanner interface {
	Scan(dest ...any) error
}

func scanPool(sc poolScanner) (Pool, error) {
	var p Pool
	var ruleRaw []byte
	if err := sc.Scan(&p.ID, &p.ProjectID, &p.Name, &p.Description, &ruleRaw, &p.MinDomainSamples, &p.SnapshotSeq, &p.CreatedAt, &p.UpdatedAt); err != nil {
		return Pool{}, err
	}
	p.CreatedAt, p.UpdatedAt = p.CreatedAt.UTC(), p.UpdatedAt.UTC()
	p.DomainRule = DomainRule{Mode: DomainModeLeafFolder, DefaultDomain: defaultDomainName}
	if len(ruleRaw) > 0 {
		_ = json.Unmarshal(ruleRaw, &p.DomainRule)
	}
	p.Domains = []DomainStat{}
	return p, nil
}

func (s *Service) decoratePool(ctx context.Context, p *Pool) error {
	rows, err := s.db.Query(ctx, `
		SELECT i.domain_key,
		       count(*) FILTER (WHERE i.status = 'staging')::int AS staging_cnt,
		       count(*) FILTER (WHERE i.status = 'verified')::int AS verified_cnt,
		       count(*) FILTER (WHERE i.status = 'verified' AND i.is_dedup_kept)::int AS verified_kept_cnt,
		       count(*) FILTER (WHERE i.status = 'rejected')::int AS rejected_cnt,
		       count(*) FILTER (WHERE NOT i.is_dedup_kept)::int AS dedup_dropped_cnt
		FROM ok_pool_items i
		JOIN datasets d ON d.id = i.dataset_id
		WHERE i.pool_id = $1 AND d.deleted_at IS NULL
		GROUP BY i.domain_key
		ORDER BY i.domain_key ASC`, p.ID)
	if err != nil {
		return err
	}
	defer rows.Close()
	domains := make([]DomainStat, 0)
	var stagingTotal, verifiedTotal, rejectedTotal, belowMin int
	for rows.Next() {
		var d DomainStat
		if err := rows.Scan(&d.DomainKey, &d.StagingCount, &d.VerifiedCount, &d.VerifiedKeptCount, &d.RejectedCount, &d.DedupDroppedCount); err != nil {
			return err
		}
		d.BelowMinimum = (d.StagingCount > 0 || d.VerifiedCount > 0) && d.VerifiedKeptCount < p.MinDomainSamples
		if d.BelowMinimum {
			belowMin++
		}
		stagingTotal += d.StagingCount
		verifiedTotal += d.VerifiedCount
		rejectedTotal += d.RejectedCount
		domains = append(domains, d)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	p.Domains = domains
	p.DomainCount = len(domains)
	p.StagingCount = stagingTotal
	p.VerifiedCount = verifiedTotal
	p.RejectedCount = rejectedTotal
	p.BelowMinDomains = belowMin

	a, err := s.latestAudit(ctx, p.ID)
	if err != nil {
		return err
	}
	p.LatestAudit = a
	snap, err := s.latestSnapshot(ctx, p.ID)
	if err != nil {
		return err
	}
	p.LatestSnapshot = snap
	return nil
}

// CreatePool creates a new OK sample pool under a project.
func (s *Service) CreatePool(ctx context.Context, projectID int64, in CreatePoolInput) (Pool, error) {
	if err := s.ensureProject(ctx, projectID); err != nil {
		return Pool{}, err
	}
	name := strings.TrimSpace(in.Name)
	if name == "" || len([]rune(name)) > 100 {
		return Pool{}, &Error{Kind: ErrInvalid, Message: "OK 样本库名称不能为空且不能超过 100 个字符"}
	}
	desc := strings.TrimSpace(in.Description)
	if len([]rune(desc)) > 500 {
		return Pool{}, &Error{Kind: ErrInvalid, Message: "描述不能超过 500 个字符"}
	}
	rule, err := NormalizeDomainRule(in.DomainRule)
	if err != nil {
		return Pool{}, err
	}
	minSamples := defaultMinDomSample
	if in.MinDomainSamples != nil {
		if *in.MinDomainSamples < 1 || *in.MinDomainSamples > 10000 {
			return Pool{}, &Error{Kind: ErrInvalid, Message: "单域最低样本数须在 1–10000 之间"}
		}
		minSamples = *in.MinDomainSamples
	}
	ruleJSON, _ := json.Marshal(rule)
	var id int64
	err = s.db.QueryRow(ctx, `INSERT INTO ok_pools (project_id, name, description, domain_rule, min_domain_samples)
		VALUES ($1, $2, $3, $4, $5) RETURNING id`,
		projectID, name, desc, ruleJSON, minSamples).Scan(&id)
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return Pool{}, &Error{Kind: ErrConflict, Message: "该项目下已存在同名 OK 样本库"}
		}
		return Pool{}, err
	}
	return s.GetPool(ctx, projectID, id)
}

// UpdatePool updates pool metadata, domain extraction rule, and optionally recomputes domain_key for all items.
func (s *Service) UpdatePool(ctx context.Context, projectID, poolID int64, in UpdatePoolInput) (Pool, error) {
	cur, err := s.GetPool(ctx, projectID, poolID)
	if err != nil {
		return Pool{}, err
	}
	name := cur.Name
	if in.Name != nil {
		name = strings.TrimSpace(*in.Name)
		if name == "" || len([]rune(name)) > 100 {
			return Pool{}, &Error{Kind: ErrInvalid, Message: "OK 样本库名称不能为空且不能超过 100 个字符"}
		}
	}
	desc := cur.Description
	if in.Description != nil {
		desc = strings.TrimSpace(*in.Description)
		if len([]rune(desc)) > 500 {
			return Pool{}, &Error{Kind: ErrInvalid, Message: "描述不能超过 500 个字符"}
		}
	}
	rule := cur.DomainRule
	if in.DomainRule != nil {
		r, rErr := NormalizeDomainRule(in.DomainRule)
		if rErr != nil {
			return Pool{}, rErr
		}
		rule = r
	}
	minSamples := cur.MinDomainSamples
	if in.MinDomainSamples != nil {
		if *in.MinDomainSamples < 1 || *in.MinDomainSamples > 10000 {
			return Pool{}, &Error{Kind: ErrInvalid, Message: "单域最低样本数须在 1–10000 之间"}
		}
		minSamples = *in.MinDomainSamples
	}
	ruleJSON, _ := json.Marshal(rule)

	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `UPDATE ok_pools
			SET name = $2, description = $3, domain_rule = $4, min_domain_samples = $5, updated_at = now()
			WHERE id = $1 AND deleted_at IS NULL`,
			poolID, name, desc, ruleJSON, minSamples); err != nil {
			return err
		}
		if in.RecomputeDomains {
			rows, err := tx.Query(ctx, `SELECT i.id, di.rel_path
				FROM ok_pool_items i
				JOIN dataset_images di ON di.id = i.image_id
				WHERE i.pool_id = $1`, poolID)
			if err != nil {
				return err
			}
			type pair struct {
				id      int64
				relPath string
			}
			var pairs []pair
			for rows.Next() {
				var x pair
				if err := rows.Scan(&x.id, &x.relPath); err != nil {
					rows.Close()
					return err
				}
				pairs = append(pairs, x)
			}
			if err := rows.Err(); err != nil {
				rows.Close()
				return err
			}
			rows.Close()
			for _, x := range pairs {
				dk := ExtractDomainKey(x.relPath, rule, "")
				if _, err := tx.Exec(ctx, `UPDATE ok_pool_items SET domain_key = $2, updated_at = now() WHERE id = $1`, x.id, dk); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		var pgErr *pgconn.PgError
		if errors.As(err, &pgErr) && pgErr.Code == "23505" {
			return Pool{}, &Error{Kind: ErrConflict, Message: "该项目下已存在同名 OK 样本库"}
		}
		return Pool{}, err
	}
	return s.GetPool(ctx, projectID, poolID)
}

// DeletePool soft-deletes an OK pool.
func (s *Service) DeletePool(ctx context.Context, projectID, poolID int64) error {
	if err := s.ensureProject(ctx, projectID); err != nil {
		return err
	}
	return pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var lockedID int64
		if err := tx.QueryRow(ctx, `SELECT id FROM ok_pools
			WHERE id = $1 AND project_id = $2 AND deleted_at IS NULL FOR UPDATE`, poolID, projectID).Scan(&lockedID); err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return &Error{Kind: ErrNotFound, Message: "OK 样本库不存在"}
			}
			return err
		}
		var activeAudits int
		if err := tx.QueryRow(ctx, `SELECT count(*) FROM ok_pool_audits WHERE pool_id = $1 AND status IN ('queued', 'running')`, poolID).Scan(&activeAudits); err != nil {
			return err
		}
		if activeAudits > 0 {
			return &Error{Kind: ErrConflict, Message: "该 OK 样本库有正在进行的净化体检任务，请先取消后再删除"}
		}
		_, err := tx.Exec(ctx, `UPDATE ok_pools SET deleted_at = now(), updated_at = now() WHERE id = $1`, poolID)
		return err
	})
}

// ListItems queries pool items with filtering, sorting (LOO outliers first by default), and pagination.
func (s *Service) ListItems(ctx context.Context, projectID, poolID int64, q ListItemsQuery) (ListItemsResult, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return ListItemsResult{}, err
	}
	page := q.Page
	if page <= 0 {
		page = 1
	}
	pageSize := q.PageSize
	if pageSize <= 0 {
		pageSize = 60
	}
	if pageSize > 200 {
		pageSize = 200
	}

	conds := []string{"i.pool_id = $1", "d.deleted_at IS NULL"}
	args := []any{poolID}
	argIdx := 2
	if st := strings.TrimSpace(q.Status); st != "" && st != "all" {
		if st != StatusStaging && st != StatusVerified && st != StatusRejected {
			return ListItemsResult{}, &Error{Kind: ErrInvalid, Message: "无效的样本状态筛选"}
		}
		conds = append(conds, fmt.Sprintf("i.status = $%d", argIdx))
		args = append(args, st)
		argIdx++
	}
	if dk := strings.TrimSpace(q.DomainKey); dk != "" {
		conds = append(conds, fmt.Sprintf("i.domain_key = $%d", argIdx))
		args = append(args, dk)
		argIdx++
	}
	if q.OnlyDedupKept {
		conds = append(conds, "i.is_dedup_kept = true")
	}
	if search := strings.TrimSpace(q.Search); search != "" {
		conds = append(conds, fmt.Sprintf("(di.rel_path ILIKE $%d ESCAPE '\\' OR i.domain_key ILIKE $%d ESCAPE '\\' OR i.note ILIKE $%d ESCAPE '\\')", argIdx, argIdx, argIdx))
		args = append(args, "%"+escapeLikePattern(search)+"%")
		argIdx++
	}
	whereSQL := strings.Join(conds, " AND ")

	var total int
	countSQL := fmt.Sprintf(`SELECT count(*)
		FROM ok_pool_items i
		JOIN dataset_images di ON di.id = i.image_id
		JOIN datasets d ON d.id = i.dataset_id
		WHERE %s`, whereSQL)
	if err := s.db.QueryRow(ctx, countSQL, args...).Scan(&total); err != nil {
		return ListItemsResult{}, err
	}

	orderBy := "i.loo_score DESC NULLS LAST, i.id DESC"
	switch strings.ToLower(strings.TrimSpace(q.Sort)) {
	case "loo_asc":
		orderBy = "i.loo_score ASC NULLS LAST, i.id DESC"
	case "newest":
		orderBy = "i.created_at DESC, i.id DESC"
	}

	listSQL := fmt.Sprintf(`SELECT i.id, i.pool_id, i.dataset_id, d.name, i.image_id, di.rel_path,
		       di.width, di.height, i.domain_key, i.status, i.source_kind, i.source_meta,
		       i.loo_score, i.loo_rank_pct, i.dedup_cluster_id, i.is_dedup_kept,
		       i.audit_heatmap, i.note, i.verified_at, i.created_at, i.updated_at
		FROM ok_pool_items i
		JOIN dataset_images di ON di.id = i.image_id
		JOIN datasets d ON d.id = i.dataset_id
		WHERE %s
		ORDER BY %s
		LIMIT $%d OFFSET $%d`, whereSQL, orderBy, argIdx, argIdx+1)
	listArgs := append(slices.Clone(args), pageSize, (page-1)*pageSize)

	rows, err := s.db.Query(ctx, listSQL, listArgs...)
	if err != nil {
		return ListItemsResult{}, err
	}
	defer rows.Close()
	items := make([]PoolItem, 0)
	for rows.Next() {
		var it PoolItem
		var meta []byte
		if err := rows.Scan(
			&it.ID, &it.PoolID, &it.DatasetID, &it.DatasetName, &it.ImageID, &it.RelPath,
			&it.Width, &it.Height, &it.DomainKey, &it.Status, &it.SourceKind, &meta,
			&it.LOOScore, &it.LOORankPct, &it.DedupClusterID, &it.IsDedupKept,
			&it.AuditHeatmap, &it.Note, &it.VerifiedAt, &it.CreatedAt, &it.UpdatedAt,
		); err != nil {
			return ListItemsResult{}, err
		}
		it.FileName = path.Base(strings.ReplaceAll(it.RelPath, "\\", "/"))
		it.HasHeatmap = strings.TrimSpace(it.AuditHeatmap) != ""
		if len(meta) == 0 {
			it.SourceMeta = json.RawMessage(`{}`)
		} else {
			it.SourceMeta = json.RawMessage(meta)
		}
		it.CreatedAt, it.UpdatedAt = it.CreatedAt.UTC(), it.UpdatedAt.UTC()
		if it.VerifiedAt != nil {
			t := it.VerifiedAt.UTC()
			it.VerifiedAt = &t
		}
		items = append(items, it)
	}
	if err := rows.Err(); err != nil {
		return ListItemsResult{}, err
	}
	return ListItemsResult{Items: items, Total: total, Page: page, PageSize: pageSize}, nil
}

// ListImportSources returns project datasets (with empty counts & leaf folders) and ready reviews
// (with p3_ok & p2_yolo_fp bucket counts) to power the multi-source import dialog.
func (s *Service) ListImportSources(ctx context.Context, projectID int64) (ImportSources, error) {
	if err := s.ensureProject(ctx, projectID); err != nil {
		return ImportSources{}, err
	}

	// 1. Datasets: project datasets first, plus unbound datasets (e.g. standalone OK test sets like DS 21).
	dsRows, err := s.db.Query(ctx, `
		SELECT d.id, d.name, d.image_count, d.empty_count, d.annotated_count,
		       GREATEST(0, d.image_count - d.annotated_count - d.empty_count - d.invalid_count) AS none_count
		FROM datasets d
		WHERE d.deleted_at IS NULL
		  AND (EXISTS (SELECT 1 FROM project_datasets pd WHERE pd.project_id = $1 AND pd.dataset_id = d.id)
		       OR NOT EXISTS (SELECT 1 FROM project_datasets pd2 WHERE pd2.dataset_id = d.id))
		ORDER BY EXISTS (SELECT 1 FROM project_datasets pd WHERE pd.project_id = $1 AND pd.dataset_id = d.id) DESC,
		         d.empty_count DESC, d.id DESC`, projectID)
	if err != nil {
		return ImportSources{}, err
	}
	datasets := make([]ImportSourceDataset, 0)
	dsIdx := make(map[int64]int)
	var dsIDs []int64
	for dsRows.Next() {
		var d ImportSourceDataset
		if err := dsRows.Scan(&d.ID, &d.Name, &d.ImageCount, &d.EmptyCount, &d.AnnotatedCount, &d.NoneCount); err != nil {
			dsRows.Close()
			return ImportSources{}, err
		}
		d.LeafFolders = []FolderInfo{}
		dsIdx[d.ID] = len(datasets)
		dsIDs = append(dsIDs, d.ID)
		datasets = append(datasets, d)
	}
	if err := dsRows.Err(); err != nil {
		dsRows.Close()
		return ImportSources{}, err
	}
	dsRows.Close()

	if len(dsIDs) > 0 {
		fRows, err := s.db.Query(ctx, `
			WITH norm AS (
				SELECT dataset_id,
				       annotation_state,
				       ltrim(regexp_replace(replace(rel_path, '\', '/'), '/+', '/', 'g'), '/') AS norm_path
				FROM dataset_images
				WHERE dataset_id = ANY($1)
			)
			SELECT dataset_id,
			       COALESCE(
			           NULLIF(
			               CASE WHEN position('/' in norm_path) > 0
			                    THEN split_part(regexp_replace(norm_path, '/[^/]+$', ''), '/',
			                                    array_length(string_to_array(regexp_replace(norm_path, '/[^/]+$', ''), '/'), 1))
			                    ELSE '' END,
			               ''
			           ),
			           '(root)'
			       ) AS leaf_dir,
			       count(*)::int AS total,
			       count(*) FILTER (WHERE annotation_state = 'empty')::int AS empty_cnt
			FROM norm
			GROUP BY dataset_id, leaf_dir
			ORDER BY dataset_id, leaf_dir`, dsIDs)
		if err != nil {
			return ImportSources{}, err
		}
		for fRows.Next() {
			var did int64
			var fi FolderInfo
			if err := fRows.Scan(&did, &fi.Name, &fi.Total, &fi.EmptyCount); err != nil {
				fRows.Close()
				return ImportSources{}, err
			}
			if idx, ok := dsIdx[did]; ok {
				datasets[idx].LeafFolders = append(datasets[idx].LeafFolders, fi)
			}
		}
		if err := fRows.Err(); err != nil {
			fRows.Close()
			return ImportSources{}, err
		}
		fRows.Close()
	}

	// 2. Ready reviews associated with this project OR touching any dataset of this project.
	rvRows, err := s.db.Query(ctx, `
		SELECT r.id, r.name, r.source_kind, r.created_at,
		       count(ri.image_id)::int AS total_cnt,
		       count(ri.image_id) FILTER (WHERE ri.ok_sample)::int AS manual_ok,
		       count(ri.image_id) FILTER (WHERE ri.ai_metadata->>'triage_bucket' = 'p3_ok')::int AS p3_ok,
		       count(ri.image_id) FILTER (WHERE ri.ai_metadata->>'triage_bucket' = 'p2_yolo_fp')::int AS p2_fp
		FROM reviews r
		LEFT JOIN review_images ri ON ri.review_id = r.id
		WHERE r.status = 'ready'
		  AND (r.project_id = $1
		       OR EXISTS (
		           SELECT 1 FROM review_datasets rd
		           JOIN project_datasets pd ON pd.dataset_id = rd.dataset_id
		           WHERE rd.review_id = r.id AND pd.project_id = $1
		       ))
		GROUP BY r.id
		ORDER BY r.id DESC
		LIMIT 50`, projectID)
	if err != nil {
		return ImportSources{}, err
	}
	reviews := make([]ImportSourceReview, 0)
	for rvRows.Next() {
		var r ImportSourceReview
		if err := rvRows.Scan(&r.ID, &r.Name, &r.SourceKind, &r.CreatedAt, &r.TotalCount, &r.ManualOKCount, &r.P3OKCount, &r.P2FPCount); err != nil {
			rvRows.Close()
			return ImportSources{}, err
		}
		r.CreatedAt = r.CreatedAt.UTC()
		reviews = append(reviews, r)
	}
	if err := rvRows.Err(); err != nil {
		rvRows.Close()
		return ImportSources{}, err
	}
	rvRows.Close()

	return ImportSources{Datasets: datasets, Reviews: reviews}, nil
}

// ImportFromDataset zero-copy imports matching images from a dataset into the OK pool.
func (s *Service) ImportFromDataset(ctx context.Context, projectID, poolID int64, in ImportDatasetInput) (ImportResult, error) {
	pool, err := s.GetPool(ctx, projectID, poolID)
	if err != nil {
		return ImportResult{}, err
	}
	if in.DatasetID <= 0 {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "请选择要导入的数据集"}
	}
	var dsExists bool
	if err := s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM datasets WHERE id = $1 AND deleted_at IS NULL)`, in.DatasetID).Scan(&dsExists); err != nil {
		return ImportResult{}, err
	}
	if !dsExists {
		return ImportResult{}, &Error{Kind: ErrNotFound, Message: "所选数据集不存在"}
	}

	annState := strings.ToLower(strings.TrimSpace(in.AnnotationState))
	if annState == "" {
		annState = "empty"
	}
	if annState != "empty" && annState != "none" && annState != "all" {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "标注状态筛选只能是 empty、none 或 all"}
	}

	targetStatus := strings.ToLower(strings.TrimSpace(in.TargetStatus))
	if targetStatus == "" {
		if annState == "empty" {
			targetStatus = StatusVerified
		} else {
			targetStatus = StatusStaging
		}
	}
	if targetStatus != StatusStaging && targetStatus != StatusVerified {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "目标池只能是 staging（候选池）或 verified（正式池）"}
	}

	conds := []string{"dataset_id = $1"}
	args := []any{in.DatasetID}
	argIdx := 2
	if annState != "all" {
		conds = append(conds, fmt.Sprintf("annotation_state = $%d", argIdx))
		args = append(args, annState)
		argIdx++
	}
	if pref := strings.Trim(strings.ReplaceAll(strings.TrimSpace(in.PathPrefix), "\\", "/"), "/"); pref != "" {
		conds = append(conds, fmt.Sprintf("(rel_path = $%d OR rel_path LIKE $%d ESCAPE '\\')", argIdx, argIdx+1))
		args = append(args, pref, escapeLikePattern(pref)+"/%")
		argIdx += 2
	}
	if len(in.ImageIDs) > 0 {
		conds = append(conds, fmt.Sprintf("id = ANY($%d)", argIdx))
		args = append(args, in.ImageIDs)
		argIdx++
	}

	query := fmt.Sprintf(`SELECT id, rel_path FROM dataset_images WHERE %s ORDER BY id ASC`, strings.Join(conds, " AND "))
	rows, err := s.db.Query(ctx, query, args...)
	if err != nil {
		return ImportResult{}, err
	}
	type cand struct {
		imageID   int64
		relPath   string
		domainKey string
	}
	var cands []cand
	leafFilter := strings.TrimSpace(in.LeafFolder)
	for rows.Next() {
		var c cand
		if err := rows.Scan(&c.imageID, &c.relPath); err != nil {
			rows.Close()
			return ImportResult{}, err
		}
		if leafFilter != "" {
			actualLeaf := ExtractDomainKey(c.relPath, DomainRule{Mode: DomainModeLeafFolder, DefaultDomain: "(root)"}, "")
			if actualLeaf != leafFilter {
				continue
			}
		}
		c.domainKey = ExtractDomainKey(c.relPath, pool.DomainRule, in.DomainOverride)
		cands = append(cands, c)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return ImportResult{}, err
	}
	rows.Close()

	sourceKind := SourceDatasetEmpty
	if annState != "empty" {
		if strings.TrimSpace(in.PathPrefix) != "" || leafFilter != "" {
			sourceKind = SourceDatasetSubfolder
		} else {
			sourceKind = SourceOther
		}
	}
	switch strings.TrimSpace(in.SourceKindOverride) {
	case SourceManualUpload, SourceDatasetEmpty, SourceDatasetSubfolder, SourceUnlabeledScreen, SourceOther:
		sourceKind = strings.TrimSpace(in.SourceKindOverride)
	}
	metaBytes, _ := json.Marshal(map[string]any{
		"dataset_id":       in.DatasetID,
		"annotation_state": annState,
		"path_prefix":      strings.TrimSpace(in.PathPrefix),
		"leaf_folder":      leafFilter,
	})

	perDomLimit := in.MaxPerDomain
	domainCounts := make(map[string]int)
	imported := 0
	skipped := 0
	matched := len(cands)

	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var verifiedAt any
		if targetStatus == StatusVerified {
			verifiedAt = time.Now().UTC()
		}
		for _, c := range cands {
			if perDomLimit > 0 && domainCounts[c.domainKey] >= perDomLimit {
				continue
			}
			tag, err := tx.Exec(ctx, `INSERT INTO ok_pool_items
				(pool_id, dataset_id, image_id, domain_key, status, source_kind, source_meta, verified_at)
				VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
				ON CONFLICT (pool_id, image_id) DO NOTHING`,
				poolID, in.DatasetID, c.imageID, c.domainKey, targetStatus, sourceKind, metaBytes, verifiedAt)
			if err != nil {
				return err
			}
			if tag.RowsAffected() > 0 {
				imported++
				domainCounts[c.domainKey]++
			} else {
				skipped++
			}
		}
		if imported > 0 {
			_, _ = tx.Exec(ctx, `UPDATE ok_pools SET updated_at = now() WHERE id = $1`, poolID)
		}
		return nil
	})
	if err != nil {
		return ImportResult{}, err
	}
	return ImportResult{
		Imported:        imported,
		SkippedExisting: skipped,
		Matched:         matched,
		TargetStatus:    targetStatus,
		DomainCounts:    domainCounts,
	}, nil
}

// ImportFromReviews imports OK images from one or more ready reviews:
//   - Manual OK samples (include_manual_ok): always union across selected reviews with no
//     per-domain cap. Defaults to verified (and always goes to verified when mixed with AI
//     triage buckets); existing staging items are promoted to verified while existing verified
//     and rejected items are skipped.
//   - AI triage buckets (triage_buckets, e.g., p3_ok, p2_yolo_fp): respects consensus
//     (intersection/union), max_per_domain, and target_status (defaults to staging).
func (s *Service) ImportFromReviews(ctx context.Context, projectID, poolID int64, in ImportReviewInput) (ImportResult, error) {
	pool, err := s.GetPool(ctx, projectID, poolID)
	if err != nil {
		return ImportResult{}, err
	}
	reviewIDs := make([]int64, 0, len(in.ReviewIDs))
	for _, id := range in.ReviewIDs {
		if id > 0 && !slices.Contains(reviewIDs, id) {
			reviewIDs = append(reviewIDs, id)
		}
	}
	if len(reviewIDs) == 0 {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "请至少选择一个审图任务"}
	}
	buckets := make([]string, 0, len(in.TriageBuckets))
	for _, b := range in.TriageBuckets {
		b = strings.TrimSpace(b)
		if b != "" && !slices.Contains(buckets, b) {
			buckets = append(buckets, b)
		}
	}
	hasManual := in.IncludeManualOK
	hasBuckets := len(buckets) > 0
	if !hasManual && !hasBuckets {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "请至少勾选「人工审查 OK 图」或一个 AI 分桶（如 p3_ok、p2_yolo_fp）"}
	}
	consensus := strings.ToLower(strings.TrimSpace(in.Consensus))
	if consensus == "" {
		consensus = "intersection"
	}
	if consensus != "intersection" && consensus != "union" {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "多审图合并模式只能是 intersection（交集）或 union（并集）"}
	}
	reqTarget := strings.ToLower(strings.TrimSpace(in.TargetStatus))
	if reqTarget != "" && reqTarget != StatusStaging && reqTarget != StatusVerified {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "目标池只能是 staging 或 verified"}
	}
	var manualTarget, aiTarget string
	switch {
	case hasManual && !hasBuckets:
		manualTarget = reqTarget
		if manualTarget == "" {
			manualTarget = StatusVerified
		}
	case hasManual && hasBuckets:
		// Mixed import: manually reviewed OK samples always go directly to the verified pool;
		// AI triage buckets follow target_status (defaulting to staging).
		manualTarget = StatusVerified
		aiTarget = reqTarget
		if aiTarget == "" {
			aiTarget = StatusStaging
		}
	default:
		aiTarget = reqTarget
		if aiTarget == "" {
			aiTarget = StatusStaging
		}
	}

	// Verify all requested reviews exist and are ready.
	var readyCount int
	if err := s.db.QueryRow(ctx, `SELECT count(*) FROM reviews WHERE id = ANY($1) AND status = 'ready'`, reviewIDs).Scan(&readyCount); err != nil {
		return ImportResult{}, err
	}
	if readyCount != len(reviewIDs) {
		return ImportResult{}, &Error{Kind: ErrInvalid, Message: "所选审图任务中存在不存在或尚未就绪的记录"}
	}

	type manualCand struct {
		datasetID int64
		imageID   int64
		relPath   string
		reviewID  int64
		domainKey string
	}
	var manualCands []manualCand
	manualSeen := make(map[int64]bool)
	if hasManual {
		mRows, err := s.db.Query(ctx, `
			SELECT DISTINCT ON (di.id) di.dataset_id, di.id, di.rel_path, ri.review_id
			FROM review_images ri
			JOIN dataset_images di ON di.id = ri.image_id
			JOIN datasets d ON d.id = di.dataset_id
			WHERE ri.review_id = ANY($1)
			  AND ri.ok_sample = true
			  AND d.deleted_at IS NULL
			ORDER BY di.id ASC, ri.review_id DESC`,
			reviewIDs)
		if err != nil {
			return ImportResult{}, err
		}
		for mRows.Next() {
			var c manualCand
			if err := mRows.Scan(&c.datasetID, &c.imageID, &c.relPath, &c.reviewID); err != nil {
				mRows.Close()
				return ImportResult{}, err
			}
			c.domainKey = ExtractDomainKey(c.relPath, pool.DomainRule, in.DomainOverride)
			manualCands = append(manualCands, c)
			manualSeen[c.imageID] = true
		}
		if err := mRows.Err(); err != nil {
			mRows.Close()
			return ImportResult{}, err
		}
		mRows.Close()
	}

	type aiCand struct {
		datasetID int64
		imageID   int64
		relPath   string
		bucket    string
		domainKey string
	}
	var aiCands []aiCand
	if hasBuckets {
		minMatches := 1
		if consensus == "intersection" {
			minMatches = len(reviewIDs)
		}
		// Deterministic pseudo-random spread via md5(image_id) when max_per_domain is capped so we sample across time batches.
		rows, err := s.db.Query(ctx, `
			SELECT di.dataset_id, di.id, di.rel_path,
			       min(ri.ai_metadata->>'triage_bucket') AS bucket
			FROM review_images ri
			JOIN dataset_images di ON di.id = ri.image_id
			JOIN datasets d ON d.id = di.dataset_id
			WHERE ri.review_id = ANY($1)
			  AND ri.ai_metadata->>'triage_bucket' = ANY($2)
			  AND d.deleted_at IS NULL
			GROUP BY di.dataset_id, di.id, di.rel_path
			HAVING count(DISTINCT ri.review_id) >= $3
			ORDER BY md5(di.id::text) ASC`,
			reviewIDs, buckets, minMatches)
		if err != nil {
			return ImportResult{}, err
		}
		for rows.Next() {
			var c aiCand
			if err := rows.Scan(&c.datasetID, &c.imageID, &c.relPath, &c.bucket); err != nil {
				rows.Close()
				return ImportResult{}, err
			}
			if manualSeen[c.imageID] {
				continue // Already handled with higher precedence as manually verified OK.
			}
			c.domainKey = ExtractDomainKey(c.relPath, pool.DomainRule, in.DomainOverride)
			aiCands = append(aiCands, c)
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return ImportResult{}, err
		}
		rows.Close()
	}

	perDomLimit := in.MaxPerDomain
	domainCounts := make(map[string]int)
	aiDomainCounts := make(map[string]int)
	imported := 0
	promotedExisting := 0
	skipped := 0
	manualAddedOrPromoted := 0
	matched := len(manualCands) + len(aiCands)
	overrideDomain := strings.TrimSpace(in.DomainOverride) != ""

	err = pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		now := time.Now().UTC()

		// 1. Manual OK samples: union across reviews, no per-domain cap.
		if len(manualCands) > 0 {
			var manualVerifiedAt any
			if manualTarget == StatusVerified {
				manualVerifiedAt = now
			}
			for _, c := range manualCands {
				metaBytes, _ := json.Marshal(map[string]any{
					"review_ids":       reviewIDs,
					"source_review_id": c.reviewID,
					"manual_ok":        true,
				})
				tag, err := tx.Exec(ctx, `INSERT INTO ok_pool_items
					(pool_id, dataset_id, image_id, domain_key, status, source_kind, source_meta, verified_at)
					VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
					ON CONFLICT (pool_id, image_id) DO NOTHING`,
					poolID, c.datasetID, c.imageID, c.domainKey, manualTarget, SourceReviewManualOK, metaBytes, manualVerifiedAt)
				if err != nil {
					return err
				}
				if tag.RowsAffected() > 0 {
					imported++
					manualAddedOrPromoted++
					domainCounts[c.domainKey]++
					continue
				}
				// Already in pool: when importing manual OK to verified, promote existing staging items
				// into verified (while leaving verified and rejected items untouched).
				if manualTarget == StatusVerified {
					var promotedDomain string
					var promoteErr error
					if overrideDomain {
						promoteErr = tx.QueryRow(ctx, `UPDATE ok_pool_items
							SET status = 'verified', domain_key = $3, source_kind = $4, source_meta = $5,
							    verified_at = $6, updated_at = now()
							WHERE pool_id = $1 AND image_id = $2 AND status = 'staging'
							RETURNING domain_key`,
							poolID, c.imageID, c.domainKey, SourceReviewManualOK, metaBytes, now).Scan(&promotedDomain)
					} else {
						promoteErr = tx.QueryRow(ctx, `UPDATE ok_pool_items
							SET status = 'verified', source_kind = $3, source_meta = $4,
							    verified_at = $5, updated_at = now()
							WHERE pool_id = $1 AND image_id = $2 AND status = 'staging'
							RETURNING domain_key`,
							poolID, c.imageID, SourceReviewManualOK, metaBytes, now).Scan(&promotedDomain)
					}
					if promoteErr == nil {
						promotedExisting++
						manualAddedOrPromoted++
						domainCounts[promotedDomain]++
						continue
					}
					if !errors.Is(promoteErr, pgx.ErrNoRows) {
						return promoteErr
					}
				}
				skipped++
			}
		}

		// 2. AI triage buckets: respects consensus, max_per_domain, and aiTarget.
		if len(aiCands) > 0 {
			var aiVerifiedAt any
			if aiTarget == StatusVerified {
				aiVerifiedAt = now
			}
			for _, c := range aiCands {
				if perDomLimit > 0 && aiDomainCounts[c.domainKey] >= perDomLimit {
					continue
				}
				sourceKind := SourceReviewP3OK
				if c.bucket == "p2_yolo_fp" {
					sourceKind = SourceReviewP2FP
				}
				metaBytes, _ := json.Marshal(map[string]any{
					"review_ids":     reviewIDs,
					"consensus":      consensus,
					"triage_bucket":  c.bucket,
					"triage_buckets": buckets,
				})
				tag, err := tx.Exec(ctx, `INSERT INTO ok_pool_items
					(pool_id, dataset_id, image_id, domain_key, status, source_kind, source_meta, verified_at)
					VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
					ON CONFLICT (pool_id, image_id) DO NOTHING`,
					poolID, c.datasetID, c.imageID, c.domainKey, aiTarget, sourceKind, metaBytes, aiVerifiedAt)
				if err != nil {
					return err
				}
				if tag.RowsAffected() > 0 {
					imported++
					aiDomainCounts[c.domainKey]++
					domainCounts[c.domainKey]++
				} else {
					skipped++
				}
			}
		}

		if imported > 0 || promotedExisting > 0 {
			_, _ = tx.Exec(ctx, `UPDATE ok_pools SET updated_at = now() WHERE id = $1`, poolID)
		}
		return nil
	})
	if err != nil {
		return ImportResult{}, err
	}
	resultTarget := aiTarget
	if hasManual && (!hasBuckets || manualAddedOrPromoted > 0) {
		resultTarget = manualTarget
	}
	return ImportResult{
		Imported:         imported,
		PromotedExisting: promotedExisting,
		SkippedExisting:  skipped,
		Matched:          matched,
		TargetStatus:     resultTarget,
		DomainCounts:     domainCounts,
	}, nil
}

// BatchItems performs bulk promote/reject/stage/delete/set_domain operations on pool items.
func (s *Service) BatchItems(ctx context.Context, projectID, poolID int64, in BatchActionInput) (BatchActionResult, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return BatchActionResult{}, err
	}
	if len(in.ItemIDs) == 0 {
		return BatchActionResult{}, &Error{Kind: ErrInvalid, Message: "请至少选择一张样本"}
	}
	action := strings.ToLower(strings.TrimSpace(in.Action))
	var affected int64
	err := pgx.BeginFunc(ctx, s.db, func(tx pgx.Tx) error {
		var tag pgconn.CommandTag
		var err error
		switch action {
		case "promote":
			tag, err = tx.Exec(ctx, `UPDATE ok_pool_items
				SET status = 'verified', verified_at = now(), updated_at = now()
				WHERE pool_id = $1 AND id = ANY($2)`, poolID, in.ItemIDs)
		case "reject":
			note := strings.TrimSpace(in.Note)
			if len([]rune(note)) > 500 {
				return &Error{Kind: ErrInvalid, Message: "备注不能超过 500 个字符"}
			}
			tag, err = tx.Exec(ctx, `UPDATE ok_pool_items
				SET status = 'rejected', verified_at = NULL, note = CASE WHEN $3 <> '' THEN $3 ELSE note END, updated_at = now()
				WHERE pool_id = $1 AND id = ANY($2)`, poolID, in.ItemIDs, note)
		case "stage":
			tag, err = tx.Exec(ctx, `UPDATE ok_pool_items
				SET status = 'staging', verified_at = NULL, updated_at = now()
				WHERE pool_id = $1 AND id = ANY($2)`, poolID, in.ItemIDs)
		case "delete":
			tag, err = tx.Exec(ctx, `DELETE FROM ok_pool_items WHERE pool_id = $1 AND id = ANY($2)`, poolID, in.ItemIDs)
		case "set_domain":
			dk := sanitizeDomainKey(in.DomainKey, "")
			if dk == "" {
				return &Error{Kind: ErrInvalid, Message: "目标域名称不能为空"}
			}
			tag, err = tx.Exec(ctx, `UPDATE ok_pool_items
				SET domain_key = $3, updated_at = now()
				WHERE pool_id = $1 AND id = ANY($2)`, poolID, in.ItemIDs, dk)
		default:
			return newError(ErrInvalid, "不支持的批量操作：%q", action)
		}
		if err != nil {
			return err
		}
		affected = tag.RowsAffected()
		if affected > 0 {
			_, _ = tx.Exec(ctx, `UPDATE ok_pools SET updated_at = now() WHERE id = $1`, poolID)
		}
		return nil
	})
	if err != nil {
		return BatchActionResult{}, err
	}
	return BatchActionResult{Affected: int(affected)}, nil
}

// PromoteSafeStaging promotes audited low-risk staging images into verified in one click.
func (s *Service) PromoteSafeStaging(ctx context.Context, projectID, poolID int64, in PromoteSafeInput) (PromoteSafeResult, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return PromoteSafeResult{}, err
	}
	if in.MaxLOOScore == nil && in.MaxLOORankPct == nil {
		return PromoteSafeResult{}, &Error{Kind: ErrInvalid, Message: "请至少设置 LOO 分数上限或百分位上限"}
	}
	conds := []string{
		"pool_id = $1",
		"status = 'staging'",
		"EXISTS (SELECT 1 FROM datasets d WHERE d.id = ok_pool_items.dataset_id AND d.deleted_at IS NULL)",
	}
	args := []any{poolID}
	argIdx := 2
	if dk := strings.TrimSpace(in.DomainKey); dk != "" {
		conds = append(conds, fmt.Sprintf("domain_key = $%d", argIdx))
		args = append(args, dk)
		argIdx++
	}
	if in.MaxLOOScore != nil {
		if math.IsNaN(*in.MaxLOOScore) || math.IsInf(*in.MaxLOOScore, 0) || *in.MaxLOOScore < 0 {
			return PromoteSafeResult{}, &Error{Kind: ErrInvalid, Message: "LOO 分数上限必须为非负有效数值"}
		}
		conds = append(conds, fmt.Sprintf("loo_score IS NOT NULL AND loo_score <= $%d", argIdx))
		args = append(args, *in.MaxLOOScore)
		argIdx++
	}
	if in.MaxLOORankPct != nil {
		if math.IsNaN(*in.MaxLOORankPct) || math.IsInf(*in.MaxLOORankPct, 0) || *in.MaxLOORankPct < 0 || *in.MaxLOORankPct > 100 {
			return PromoteSafeResult{}, &Error{Kind: ErrInvalid, Message: "百分位阈值须在 0–100 之间"}
		}
		conds = append(conds, fmt.Sprintf("loo_rank_pct IS NOT NULL AND loo_rank_pct <= $%d", argIdx))
		args = append(args, *in.MaxLOORankPct)
		argIdx++
	}
	if in.ExcludeDuplicates {
		conds = append(conds, "is_dedup_kept = true")
	}

	sqlStr := fmt.Sprintf(`UPDATE ok_pool_items
		SET status = 'verified', verified_at = now(), updated_at = now()
		WHERE %s`, strings.Join(conds, " AND "))
	tag, err := s.db.Exec(ctx, sqlStr, args...)
	if err != nil {
		return PromoteSafeResult{}, err
	}
	if tag.RowsAffected() > 0 {
		_, _ = s.db.Exec(ctx, `UPDATE ok_pools SET updated_at = now() WHERE id = $1`, poolID)
	}
	return PromoteSafeResult{Promoted: int(tag.RowsAffected())}, nil
}

// EnsureUploadDataset finds or creates a dedicated dataset bound to projectID on the active storage node
// so browser-uploaded pure OK images live safely on the configured storage node (e.g. NAS) with zero duplication.
func (s *Service) EnsureUploadDataset(ctx context.Context, projectID, poolID int64) (UploadDatasetRef, error) {
	if _, err := s.GetPool(ctx, projectID, poolID); err != nil {
		return UploadDatasetRef{}, err
	}
	if s.datasets == nil || s.projects == nil {
		return UploadDatasetRef{}, &Error{Kind: ErrInvalid, Message: "当前服务未启用数据集上传能力"}
	}
	proj, err := s.projects.GetProject(ctx, projectID)
	if err != nil {
		return UploadDatasetRef{}, &Error{Kind: ErrNotFound, Message: "项目不存在"}
	}
	baseName := strings.TrimSpace(proj.Name)
	dsName := baseName + "_OK正样本底库"
	if len([]rune(dsName)) > 96 {
		runes := []rune(baseName)
		dsName = string(runes[:min(len(runes), 80)]) + "_OK正样本底库"
	}

	// Reuse existing dataset if already present.
	var existingID int64
	var existingName string
	err = s.db.QueryRow(ctx, `SELECT id, name FROM datasets WHERE lower(name) = lower($1) AND deleted_at IS NULL`, dsName).Scan(&existingID, &existingName)
	if err == nil {
		_, _ = s.projects.AddDatasets(ctx, projectID, []int64{existingID})
		return UploadDatasetRef{DatasetID: existingID, DatasetName: existingName, Created: false}, nil
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return UploadDatasetRef{}, err
	}

	created, err := s.datasets.CreateDataset(ctx, dataset.CreateDatasetInput{
		Name:        dsName,
		Description: fmt.Sprintf("项目「%s」OK 样本库直传正样本底库（自动创建）", proj.Name),
	})
	if err != nil {
		if errors.Is(err, dataset.ErrConflict) || errors.Is(err, dataset.ErrNameTaken) {
			if qErr := s.db.QueryRow(ctx, `SELECT id, name FROM datasets WHERE lower(name) = lower($1) AND deleted_at IS NULL`, dsName).Scan(&existingID, &existingName); qErr == nil {
				_, _ = s.projects.AddDatasets(ctx, projectID, []int64{existingID})
				return UploadDatasetRef{DatasetID: existingID, DatasetName: existingName, Created: false}, nil
			}
		}
		return UploadDatasetRef{}, err
	}
	if _, err := s.projects.AddDatasets(ctx, projectID, []int64{created.ID}); err != nil {
		return UploadDatasetRef{}, err
	}
	return UploadDatasetRef{DatasetID: created.ID, DatasetName: created.Name, Created: true}, nil
}
